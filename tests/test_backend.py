"""Phase 4 tests: business logic in backend/functions.py.

Every test works on temporary copies of the starter files, so the real
data/ folder is never touched.
"""

import json
import multiprocessing
import re
import shutil
from datetime import date, datetime

import pytest
from filelock import FileLock

from backend import functions as f
from backend.config import STARTER_DATA_DIR, DataPaths

TODAY = date(2026, 12, 13)  # fixed "today" so date tests don't depend on the real clock


@pytest.fixture
def paths(tmp_path) -> DataPaths:
    shutil.copyfile(STARTER_DATA_DIR / "knowledge_base.md", tmp_path / "knowledge_base.md")
    shutil.copyfile(STARTER_DATA_DIR / "slots.json", tmp_path / "slots.json")
    (tmp_path / "bookings.json").write_text('{"bookings": []}')
    return DataPaths(
        knowledge_base=tmp_path / "knowledge_base.md",
        slots=tmp_path / "slots.json",
        bookings=tmp_path / "bookings.json",
        lock=tmp_path / "bookings.lock",
    )


def services(paths, *names):
    return [f.find_service(n, paths) for n in names]


def make_request(**overrides) -> f.BookingRequest:
    fields = dict(customer_name="Asha Rao", phone="9876543210", vehicle="Honda City",
                  services=["Oil change"], slot_id="S01")
    fields.update(overrides)
    return f.BookingRequest(**fields)


def slot_available(paths, slot_id) -> bool:
    return next(s for s in f.load_slots(paths) if s.id == slot_id).available


# ---------- 1-2. Prices and durations come from the knowledge base ----------

@pytest.mark.parametrize("name, price, minutes", [
    ("Oil change", 2500, 45), ("Tyre rotation", 1200, 30), ("Brake inspection", 800, 30),
    ("Full car wash", 600, 30), ("General service", 6500, 180), ("AC check & refill", 1800, 60),
])
def test_service_price_and_duration(paths, name, price, minutes):
    service = f.find_service(name, paths)
    assert (service.price_inr, service.duration_minutes) == (price, minutes)


@pytest.mark.parametrize("wording, expected", [
    ("tire rotation", "Tyre rotation"), ("OIL CHANGE", "Oil change"), ("oil chnage", "Oil change"),
])
def test_service_matching_tolerates_spelling(paths, wording, expected):
    assert f.find_service(wording, paths).name == expected


@pytest.mark.parametrize("wording", ["wheel alignment", "engine rebuild", "car loan"])
def test_unknown_service_is_not_guessed(paths, wording):
    assert f.find_service(wording, paths) is None


def test_knowledge_base_edit_updates_prices(paths):
    kb = paths.knowledge_base
    kb.write_text(kb.read_text().replace("₹1,200", "₹1,500"))
    assert f.find_service("Tyre rotation", paths).price_inr == 1500


def test_opening_hours_and_contact(paths):
    hours = f.get_opening_hours(paths)
    assert hours["Saturday"][1].strftime("%H:%M") == "14:00"
    assert hours["Wednesday"][0].strftime("%H:%M") == "08:00"
    assert hours["Sunday"] is None
    assert f.get_contact_phone(paths) == "080-1234-5678"


# ---------- 5-6. Available and unavailable slots ----------

def test_available_slots_exclude_taken_ones(paths):
    free_ids = [s.id for s in f.find_available_slots(paths=paths)]
    assert free_ids == ["S01", "S03", "S04", "S07", "S08", "S09", "S10", "S12", "S13"]


def test_earliest_slot_for_oil_change(paths):
    assert f.find_available_slots(services(paths, "Oil change"), paths=paths)[0].id == "S01"


def test_thursday_afternoon(paths):
    slots = f.find_available_slots(on_date=date(2027, 1, 14), part_of_day="afternoon", paths=paths)
    assert [s.id for s in slots] == ["S08", "S09"]


def test_taken_slot_offers_real_alternatives(paths):
    result = f.check_slot("2027-01-11", "11:00", services(paths, "Oil change"), paths, TODAY)
    assert result.status == "taken"
    assert result.options and all(s.available for s in result.options)
    assert result.options[0].date == date(2027, 1, 11)  # same day first


def test_time_with_no_slot(paths):
    result = f.check_slot("2027-01-11", "10:00", services(paths, "Oil change"), paths, TODAY)
    assert result.status == "no_slot_at_time"


@pytest.mark.parametrize("time_text", ["15:00", "3 PM", "3:00pm", "3pm"])
def test_time_formats_are_understood(paths, time_text):
    result = f.check_slot("2027-01-11", time_text, services(paths, "Oil change"), paths, TODAY)
    assert result.status == "available" and result.slot.id == "S03"


# ---------- 7. Closing-time validation ----------

def test_general_service_only_where_it_fits(paths):
    fitting = [s.id for s in f.find_available_slots(services(paths, "General service"), paths=paths)]
    # Not S07/S09/S13 (would end after closing) and not S01 (9:00-12:00 runs into the taken 11:00 slot).
    assert fitting == ["S03", "S04", "S08", "S10", "S12"]


def test_ending_exactly_at_closing_is_allowed(paths):
    result = f.check_slot("2027-01-11", "15:00", services(paths, "General service"), paths, TODAY)
    assert result.status == "available"  # 15:00 + 3h = 18:00 = closing


def test_saturday_general_service_after_two_pm_is_rejected(paths):
    result = f.check_slot("2027-01-16", "12:30", services(paths, "General service"), paths, TODAY)
    assert result.status == "ends_after_closing"
    assert "3:30 PM" in result.message
    assert result.options[0].id == "S12"  # the Saturday slot that does fit


def test_combined_services_add_up(paths):
    # Oil change 45m + AC 1h = 1h45 from 12:30 -> 14:15, after Saturday's 14:00 close.
    combined = services(paths, "Oil change", "AC check & refill")
    assert f.total_duration_minutes(combined) == 105
    assert f.check_slot("2027-01-16", "12:30", combined, paths, TODAY).status == "ends_after_closing"
    assert f.check_slot("2027-01-16", "12:30", services(paths, "AC check & refill"), paths, TODAY).status == "available"


# ---------- 8. Sunday and other invalid dates ----------

def test_sunday_is_closed(paths):
    result = f.check_slot("2027-01-17", None, [], paths, TODAY)
    assert result.status == "closed_day" and "Sunday" in result.message
    assert result.options  # still offers real slots


@pytest.mark.parametrize("bad_date, status", [
    ("2027-02-30", "invalid_date"), ("next week", "invalid_date"),
    ("2026-12-01", "past_date"), ("2026-12-14", "no_slots_on_date"),
])
def test_invalid_dates(paths, bad_date, status):
    assert f.check_slot(bad_date, None, [], paths, TODAY).status == status


# ---------- 9. Incomplete and invalid booking details ----------

def test_missing_fields_are_listed_in_asking_order(paths):
    result = f.validate_booking(f.BookingRequest(services=["Oil change"]), paths)
    assert not result.is_valid
    assert result.missing == ["customer_name", "phone", "vehicle", "slot_id"]


@pytest.mark.parametrize("field, value", [
    ("phone", "12345"), ("phone", "5876543210"), ("customer_name", "1234"),
    ("services", ["wheel alignment"]), ("slot_id", "S99"), ("slot_id", "S02"),
])
def test_invalid_details_are_rejected(paths, field, value):
    result = f.validate_booking(make_request(**{field: value}), paths)
    assert not result.is_valid and field in result.errors


@pytest.mark.parametrize("raw", ["98765 43210", "+91-9876543210", "09876543210", "919876543210"])
def test_phone_formats_are_normalised(raw):
    assert f.normalize_phone(raw) == "9876543210"


def test_loaner_only_for_long_services(paths):
    assert f.validate_booking(make_request(services=["General service"], slot_id="S03", loaner_requested=True), paths).is_valid
    result = f.validate_booking(make_request(loaner_requested=True), paths)  # oil change: 45 min
    assert "loaner_requested" in result.errors


def test_valid_request_totals(paths):
    result = f.validate_booking(make_request(services=["Oil change", "Tyre rotation"]), paths)
    assert result.is_valid
    assert (result.total_price_inr, result.total_minutes) == (3700, 75)


# ---------- 13. Changing details re-validates against the new values ----------

def test_changed_service_is_revalidated_against_slot(paths):
    assert f.validate_booking(make_request(slot_id="S13", services=["AC check & refill"]), paths).is_valid
    changed = f.validate_booking(make_request(slot_id="S13", services=["General service"]), paths)
    assert not changed.is_valid and "slot_id" in changed.errors


# ---------- 10. Successful booking ----------

def test_successful_booking_saves_and_marks_slot(paths):
    result = f.create_booking(make_request(services=["Oil change", "tire rotation"]), paths)

    assert result.success and result.status == "created"
    booking = result.booking
    assert re.fullmatch(r"GM-[A-Z2-9]{6}", booking["reference"])
    assert booking["services"] == ["Oil change", "Tyre rotation"]
    assert (booking["start_time"], booking["end_time"], booking["total_price_inr"]) == ("09:00", "10:15", 3700)

    saved = json.loads(paths.bookings.read_text())["bookings"]
    assert saved == [booking]
    raw_slot = next(s for s in json.loads(paths.slots.read_text())["slots"] if s["id"] == "S01")
    assert raw_slot["available"] is False


def test_invalid_booking_writes_nothing(paths):
    before = (paths.bookings.read_text(), paths.slots.read_text())
    result = f.create_booking(make_request(phone="123"), paths)
    assert not result.success and result.status == "invalid"
    assert (paths.bookings.read_text(), paths.slots.read_text()) == before


# ---------- 12. Duplicate / double booking ----------

def test_same_slot_cannot_be_booked_twice(paths):
    assert f.create_booking(make_request(), paths).success
    second = f.create_booking(make_request(customer_name="Ravi Kumar", phone="9123456789", vehicle="Maruti Swift"), paths)
    assert second.status == "slot_taken"
    assert second.alternatives and "S01" not in [s.id for s in second.alternatives]
    assert len(json.loads(paths.bookings.read_text())["bookings"]) == 1


def test_same_customer_car_and_day_is_a_duplicate(paths):
    assert f.create_booking(make_request(slot_id="S01"), paths).success
    again = f.create_booking(make_request(slot_id="S03", phone="+91 98765 43210"), paths)
    assert again.status == "duplicate"


def _book_in_another_process(paths, phone, start_together, results):
    request = make_request(customer_name="Racer", phone=phone, vehicle=f"Car {phone[-2:]}", slot_id="S08")
    start_together.wait()  # all processes call create_booking at the same moment
    results.put(f.create_booking(request, paths).success)


def test_concurrent_processes_cannot_double_book(paths):
    racers = 8
    ctx = multiprocessing.get_context("spawn")
    start_together, results = ctx.Barrier(racers), ctx.Queue()
    processes = [
        ctx.Process(target=_book_in_another_process, args=(paths, f"98765432{i:02d}", start_together, results))
        for i in range(racers)
    ]
    for process in processes:
        process.start()
    outcomes = [results.get(timeout=30) for _ in processes]
    for process in processes:
        process.join()

    assert outcomes.count(True) == 1
    assert len(json.loads(paths.bookings.read_text())["bookings"]) == 1


def _hold_lock(lock_path, locked, release):
    with FileLock(lock_path):
        locked.set()
        release.wait(timeout=10)


def test_busy_lock_returns_friendly_error(paths, monkeypatch):
    monkeypatch.setattr(f, "LOCK_TIMEOUT_SECONDS", 0.2)
    ctx = multiprocessing.get_context("spawn")
    locked, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_hold_lock, args=(paths.lock, locked, release))
    holder.start()
    try:
        assert locked.wait(timeout=10)
        result = f.create_booking(make_request(), paths)
    finally:
        release.set()
        holder.join()

    assert result.status == "busy" and not result.success
    assert slot_available(paths, "S01")


# ---------- 15. Booking failure and recovery ----------

def test_failed_slot_write_rolls_back_booking(paths, monkeypatch):
    real_write = f._atomic_write_json
    before = (paths.bookings.read_text(), paths.slots.read_text())

    def failing_write(path, data):
        if path == paths.slots:
            raise OSError("disk full")
        real_write(path, data)

    monkeypatch.setattr(f, "_atomic_write_json", failing_write)
    result = f.create_booking(make_request(), paths)

    assert not result.success and result.status == "storage_error"
    assert json.loads(paths.bookings.read_text()) == json.loads(before[0])  # booking removed
    assert paths.slots.read_text() == before[1]
    assert slot_available(paths, "S01")  # slot NOT left marked as taken


def test_failed_bookings_write_changes_nothing(paths, monkeypatch):
    before = (paths.bookings.read_text(), paths.slots.read_text())
    monkeypatch.setattr(f, "_atomic_write_json", lambda path, data: (_ for _ in ()).throw(OSError("read-only")))

    result = f.create_booking(make_request(), paths)

    assert result.status == "storage_error"
    assert (paths.bookings.read_text(), paths.slots.read_text()) == before


def test_crash_between_writes_still_blocks_the_slot(paths):
    """Simulate a crash after bookings.json was written but before slots.json."""
    paths.bookings.write_text(json.dumps({"bookings": [{
        "reference": "GM-CRASH1", "status": "confirmed", "slot_id": "S04",
        "phone": "9000000000", "vehicle": "X", "date": "2027-01-12", "start_time": "10:00", "end_time": "10:45",
    }]}))
    assert json.loads(paths.slots.read_text())["slots"][3]["available"] is True  # slots.json not updated
    assert not slot_available(paths, "S04")  # ...but the slot is still treated as taken
    assert f.create_booking(make_request(slot_id="S04"), paths).status == "slot_taken"


def test_no_temp_files_left_behind(paths):
    f.create_booking(make_request(), paths)
    assert not list(paths.slots.parent.glob("*.tmp"))


# ---------- Overlapping appointments (single service bay, assumption A2) ----------

def test_long_booking_blocks_the_slots_it_runs_over(paths):
    assert slot_available(paths, "S09")  # Thu 15:30
    booked = f.create_booking(make_request(services=["General service"], slot_id="S08"), paths)  # Thu 13:00-16:00
    assert booked.success

    assert not slot_available(paths, "S09")
    raw = {s["id"]: s["available"] for s in json.loads(paths.slots.read_text())["slots"]}
    assert raw["S08"] is False and raw["S09"] is False  # both marked in the same atomic write
    second = f.create_booking(make_request(customer_name="Ravi Kumar", phone="9123456789",
                                           vehicle="Maruti Swift", slot_id="S09"), paths)
    assert second.status == "slot_taken"


def test_new_booking_cannot_run_into_a_later_appointment(paths):
    # Thu 15:30 oil change first; then a General service at 13:00 would run until 16:00.
    assert f.create_booking(make_request(slot_id="S09"), paths).success
    result = f.check_slot("2027-01-14", "13:00", services(paths, "General service"), paths, TODAY)
    assert result.status == "overlaps_booking"
    assert "3:30 PM" in result.message
    assert f.check_slot("2027-01-14", "13:00", services(paths, "Oil change"), paths, TODAY).status == "available"


def test_general_service_at_monday_nine_clashes_with_taken_eleven(paths):
    result = f.check_slot("2027-01-11", "09:00", services(paths, "General service"), paths, TODAY)
    assert result.status == "overlaps_booking" and "11:00 AM" in result.message


def test_back_to_back_appointments_are_allowed(paths):
    # Saturday 09:30 General service ends 12:30, exactly when S13 starts: no overlap.
    assert f.create_booking(make_request(services=["General service"], slot_id="S12"), paths).success
    assert slot_available(paths, "S13")


# ---------- Booking cancellation ----------


LONG_BEFORE = datetime(2027, 1, 1, 10, 0)


def booked(paths, **overrides):
    result = f.create_booking(make_request(**overrides), paths)
    assert result.success
    return result.booking


def test_cancellation_policy_is_read_from_the_knowledge_base(paths):
    assert f.get_cancellation_policy(paths) == (4, 300)


def test_booking_is_found_only_with_reference_and_matching_phone(paths):
    b = booked(paths)
    assert f.find_booking(b["reference"].lower(), "+91 98765 43210", paths)["reference"] == b["reference"]
    assert f.find_booking(b["reference"], "9123456789", paths) is None  # someone else's phone
    assert f.find_booking("GM-XXXXXX", "9876543210", paths) is None     # wrong reference
    assert f.find_booking("not a ref", "9876543210", paths) is None


def test_cancel_frees_the_slot_and_keeps_the_record(paths):
    b = booked(paths)
    result = f.cancel_booking(b["reference"], "9876543210", paths, now=LONG_BEFORE)

    assert result.success and result.fee_inr == 0
    assert slot_available(paths, "S01")
    saved = json.loads(paths.bookings.read_text())["bookings"][0]
    assert saved["status"] == "cancelled" and saved["cancellation_fee_inr"] == 0
    assert f.find_booking(b["reference"], "9876543210", paths) is None  # can't cancel twice


def test_cancel_reopens_the_slots_a_long_booking_ran_over(paths):
    b = booked(paths, services=["General service"], slot_id="S08")  # Thu 13:00-16:00 blocks S09 15:30
    assert not slot_available(paths, "S09")

    f.cancel_booking(b["reference"], "9876543210", paths, now=LONG_BEFORE)

    assert slot_available(paths, "S08") and slot_available(paths, "S09")


def test_cancel_never_reopens_slots_taken_in_the_original_data(paths):
    b = booked(paths)  # Mon 9:00
    f.cancel_booking(b["reference"], "9876543210", paths, now=LONG_BEFORE)
    assert not slot_available(paths, "S02")  # Mon 11:00 was taken in starter data


def test_wrong_phone_cancels_nothing(paths):
    b = booked(paths)
    result = f.cancel_booking(b["reference"], "9123456789", paths, now=LONG_BEFORE)
    assert result.status == "not_found"
    assert not slot_available(paths, "S01")


@pytest.mark.parametrize("now, fee", [
    (datetime(2027, 1, 11, 5, 0), 0),     # exactly 4 hours before 9:00 -> still free
    (datetime(2027, 1, 11, 5, 1), 300),   # inside the 4-hour window -> ₹300
    (datetime(2027, 1, 11, 8, 59), 300),
])
def test_late_cancellation_fee(paths, now, fee):
    b = booked(paths)
    assert f.cancel_booking(b["reference"], "9876543210", paths, now=now).fee_inr == fee


def test_started_appointment_cannot_be_cancelled(paths):
    b = booked(paths)
    result = f.cancel_booking(b["reference"], "9876543210", paths, now=datetime(2027, 1, 11, 9, 0))
    assert result.status == "already_started" and not slot_available(paths, "S01")


def test_cancelled_slot_and_customer_can_book_again(paths):
    b = booked(paths)
    f.cancel_booking(b["reference"], "9876543210", paths, now=LONG_BEFORE)
    again = f.create_booking(make_request(), paths)  # same phone, car, day: no longer a duplicate
    assert again.success and again.booking["reference"] != b["reference"]


def test_failed_slot_write_rolls_the_cancellation_back(paths, monkeypatch):
    b = booked(paths)
    real_write = f._atomic_write_json

    def failing_write(path, data):
        if path == paths.slots:
            raise OSError("disk full")
        real_write(path, data)

    monkeypatch.setattr(f, "_atomic_write_json", failing_write)
    result = f.cancel_booking(b["reference"], "9876543210", paths, now=LONG_BEFORE)

    assert result.status == "storage_error"
    assert json.loads(paths.bookings.read_text())["bookings"][0]["status"] == "confirmed"
    assert not slot_available(paths, "S01")


def test_cancel_waits_for_the_booking_lock(paths, monkeypatch):
    b = booked(paths)
    monkeypatch.setattr(f, "LOCK_TIMEOUT_SECONDS", 0.2)
    ctx = multiprocessing.get_context("spawn")
    locked, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_hold_lock, args=(paths.lock, locked, release))
    holder.start()
    try:
        assert locked.wait(timeout=10)
        result = f.cancel_booking(b["reference"], "9876543210", paths, now=LONG_BEFORE)
    finally:
        release.set()
        holder.join()
    assert result.status == "busy" and not slot_available(paths, "S01")
