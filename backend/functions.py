"""All business logic for Greenfield Motors: services, hours, slots, validation, booking.

Rules of this module:
- Prices, durations, hours and phone number are PARSED from knowledge_base.md,
  never hard-coded, so editing the KB updates the booking logic too.
- Slots come only from slots.json — nothing here can invent a slot.
- The LLM never calls these functions directly with write access; the graph
  calls `create_booking` only after Python has verified customer confirmation.

Sections:
  1. Knowledge-base parsing  (services, hours, contact phone)
  2. Slots                   (reading, duration, closing-time check, search)
  3. Validation              (phone, name, vehicle, date, full booking)
  4. Booking creation        (file lock + atomic writes + rollback)
"""

import hashlib
import json
import os
import re
import secrets
import tempfile
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from difflib import get_close_matches
from pathlib import Path

from filelock import FileLock, Timeout

from backend.config import DEALERSHIP_PHONE_FALLBACK, DataPaths, default_data_paths

LOCK_TIMEOUT_SECONDS = 10
LOANER_MIN_SERVICE_MINUTES = 120  # KB: "only for services longer than 2 hours"
PARTS_OF_DAY = {  # (start inclusive, end exclusive) — assumption A6
    "morning": (time(0, 0), time(12, 0)),
    "afternoon": (time(12, 0), time(17, 0)),
    "evening": (time(17, 0), time(23, 59)),
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# =====================================================================
# 1. Knowledge-base parsing
# =====================================================================

@dataclass(frozen=True)
class Service:
    name: str
    price_inr: int
    duration_minutes: int


def _paths(paths: DataPaths | None) -> DataPaths:
    return paths or default_data_paths()


def _kb_section(kb_text: str, heading: str) -> str:
    """Return the text under '## heading' up to the next '## '."""
    match = re.search(rf"^## {re.escape(heading)}\s*$(.*?)(?=^## |\Z)", kb_text, re.M | re.S)
    if not match:
        raise ValueError(f"Knowledge base has no '## {heading}' section")
    return match.group(1)


def _parse_duration_minutes(text: str) -> int:
    """'45 min' -> 45, '1 hour' -> 60, '3 hours' -> 180."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(min|mins|minutes|hour|hours|hr|hrs)", text.strip(), re.I)
    if not match:
        raise ValueError(f"Unrecognised duration: {text!r}")
    amount, unit = float(match.group(1)), match.group(2).lower()
    return int(amount * 60) if unit.startswith("h") else int(amount)


def get_services(paths: DataPaths | None = None) -> dict[str, Service]:
    """Parse the 'Services & Pricing' table. Keys are lower-case service names."""
    kb_text = _paths(paths).knowledge_base.read_text(encoding="utf-8")
    rows = [
        line for line in _kb_section(kb_text, "Services & Pricing").splitlines()
        if line.strip().startswith("|")
    ][2:]  # skip header row and |---| separator

    services = {}
    for row in rows:
        name, price, duration = [cell.strip() for cell in row.strip().strip("|").split("|")]
        service = Service(
            name=name,
            price_inr=int(re.sub(r"[^\d]", "", price)),
            duration_minutes=_parse_duration_minutes(duration),
        )
        services[name.lower()] = service
    if not services:
        raise ValueError("No services found in the knowledge base")
    return services


def find_service(requested: str, paths: DataPaths | None = None) -> Service | None:
    """Match a customer's wording to an official service, or None.

    Handles case, 'tire'/'tyre' spelling and small typos. It does NOT guess
    loosely: 'wheel alignment' returns None because we don't offer it.
    """
    services = get_services(paths)
    cleaned = re.sub(r"\btires?\b", "tyre", requested.lower().strip())
    if cleaned in services:
        return services[cleaned]
    close = get_close_matches(cleaned, services.keys(), n=1, cutoff=0.8)
    return services[close[0]] if close else None


def _parse_clock(text: str) -> time:
    """'8:00 AM' -> time(8, 0)."""
    return datetime.strptime(text.strip().upper(), "%I:%M %p").time()


def get_opening_hours(paths: DataPaths | None = None) -> dict[str, tuple[time, time] | None]:
    """Map each weekday name to (open, close), or None when closed.

    Parses lines like '- Monday–Friday: 8:00 AM – 6:00 PM' and '- Sunday: Closed'.
    """
    kb_text = _paths(paths).knowledge_base.read_text(encoding="utf-8")
    hours: dict[str, tuple[time, time] | None] = {}
    for line in _kb_section(kb_text, "Hours").splitlines():
        match = re.match(r"-\s*(\w+)(?:\s*[–-]\s*(\w+))?:\s*(.+)", line.strip())
        if not match:
            continue
        first_day, last_day, value = match.groups()
        start = WEEKDAYS.index(first_day)
        end = WEEKDAYS.index(last_day) if last_day else start
        if value.strip().lower() == "closed":
            opening = None
        else:
            open_text, close_text = re.split(r"\s*[–-]\s*", value.strip())
            opening = (_parse_clock(open_text), _parse_clock(close_text))
        for day in WEEKDAYS[start:end + 1]:
            hours[day] = opening
    if set(hours) != set(WEEKDAYS):
        raise ValueError("Knowledge base 'Hours' section does not cover all 7 days")
    return hours


def get_contact_phone(paths: DataPaths | None = None) -> str:
    """Dealership phone number from the KB (with a safe fallback)."""
    try:
        kb_text = _paths(paths).knowledge_base.read_text(encoding="utf-8")
        match = re.search(r"Phone:\s*([\d-]+)", _kb_section(kb_text, "Contact"))
        return match.group(1) if match else DEALERSHIP_PHONE_FALLBACK
    except (OSError, ValueError):
        return DEALERSHIP_PHONE_FALLBACK


# =====================================================================
# 2. Slots
# =====================================================================

@dataclass(frozen=True)
class Slot:
    id: str
    date: date
    day: str
    time: time
    available: bool

    def label(self) -> str:
        """Human-friendly, e.g. 'Mon 11 Jan 2027, 3:00 PM'."""
        return f"{self.date:%a %d %b %Y}, {format_time(self.time)}"


def format_time(value: time) -> str:
    return datetime.combine(date.min, value).strftime("%I:%M %p").lstrip("0")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


Period = tuple[datetime, datetime]  # [start, end): ending exactly when the next one starts is fine


def _confirmed_bookings(p: DataPaths) -> list[dict]:
    if not p.bookings.exists():
        return []
    return [b for b in _read_json(p.bookings).get("bookings", []) if b.get("status") == "confirmed"]


def busy_periods(paths: DataPaths | None = None) -> list[Period]:
    """Every time range the (single) service bay is already occupied — assumption A2.

    - A confirmed booking occupies its whole start–end time.
    - A slot marked taken in slots.json with no booking record (the sample data
      has four) has an unknown length, so it blocks just its start minute.
    """
    p = _paths(paths)
    bookings = _confirmed_bookings(p)
    booked_ids = {b["slot_id"] for b in bookings}
    periods = [
        (datetime.fromisoformat(f"{b['date']}T{b['start_time']}"), datetime.fromisoformat(f"{b['date']}T{b['end_time']}"))
        for b in bookings
    ]
    for raw in _read_json(p.slots)["slots"]:
        if not raw["available"] and raw["id"] not in booked_ids:
            start = datetime.fromisoformat(f"{raw['date']}T{raw['time']}")
            periods.append((start, start + timedelta(minutes=1)))
    return periods


def first_conflict(slot: "Slot", duration_minutes: int, busy: list[Period]) -> datetime | None:
    """Start of the first busy period that [slot start, slot start + duration) would overlap."""
    start = datetime.combine(slot.date, slot.time)
    end = start + timedelta(minutes=max(duration_minutes, 1))
    clashes = [b_start for b_start, b_end in busy if start < b_end and b_start < end]
    return min(clashes) if clashes else None


def load_slots(paths: DataPaths | None = None) -> list[Slot]:
    """Read slots.json. A slot is free only if slots.json says so AND no
    confirmed booking holds it or runs over its start time (see create_booking
    for why we check bookings.json too)."""
    p = _paths(paths)
    busy = busy_periods(p)
    slots = []
    for raw in _read_json(p.slots)["slots"]:
        slot_date = date.fromisoformat(raw["date"])
        start = datetime.fromisoformat(f"{raw['date']}T{raw['time']}")
        inside_busy_period = any(b_start <= start < b_end for b_start, b_end in busy)
        slots.append(Slot(
            id=raw["id"],
            date=slot_date,
            day=WEEKDAYS[slot_date.weekday()],  # derived from the date, not trusted from JSON
            time=time.fromisoformat(raw["time"]),
            available=bool(raw["available"]) and not inside_busy_period,
        ))
    return sorted(slots, key=lambda s: (s.date, s.time))


def total_duration_minutes(services: list[Service]) -> int:
    """Services are done one after another (assumption A1), so durations add up."""
    return sum(s.duration_minutes for s in services)


def appointment_end(slot: Slot, duration_minutes: int) -> time:
    return (datetime.combine(slot.date, slot.time) + timedelta(minutes=duration_minutes)).time()


def fits_before_closing(slot: Slot, duration_minutes: int, paths: DataPaths | None = None) -> bool:
    """True if the work finishes at or before closing (ending exactly at closing is OK)."""
    hours = get_opening_hours(paths)[slot.day]
    if hours is None:
        return False
    opens, closes = hours
    start = datetime.combine(slot.date, slot.time)
    end = start + timedelta(minutes=duration_minutes)
    return start.time() >= opens and end <= datetime.combine(slot.date, closes)


def find_available_slots(
    services: list[Service] | None = None,
    on_date: date | None = None,
    part_of_day: str | None = None,
    paths: DataPaths | None = None,
) -> list[Slot]:
    """Free slots, earliest first, optionally filtered by date / part of day.

    If services are given, slots where the work would end after closing, or
    run into another appointment, are excluded (e.g. a 3-hour General service
    can't start Saturday 12:30, or Monday 9:00 when 11:00 is already taken).
    """
    duration = total_duration_minutes(services or [])
    busy = busy_periods(paths)
    results = []
    for slot in load_slots(paths):
        if not slot.available:
            continue
        if on_date and slot.date != on_date:
            continue
        if not _in_part_of_day(slot, part_of_day):
            continue
        if not fits_before_closing(slot, duration, paths):
            continue
        if first_conflict(slot, duration, busy):
            continue
        results.append(slot)
    return results


@dataclass
class AvailabilityResult:
    """Outcome of an availability check.

    `options` holds real free slots: the free slots for the requested day when
    status is "available" and no exact time was asked, otherwise the nearest
    alternatives (same day first) when the request can't be met.
    """

    status: str  # available | invalid_date | past_date | closed_day | no_slots_on_date
    #              | no_slot_at_time | taken | ends_after_closing | overlaps_booking
    #              | none_free | unknown_service
    message: str
    slot: Slot | None = None
    options: list[Slot] = field(default_factory=list)


def parse_date(text: str) -> date | None:
    try:
        return date.fromisoformat(text.strip())
    except (ValueError, AttributeError):
        return None


def parse_time(text: str) -> time | None:
    """Accepts '14:00', '2 PM', '2:30pm', '2pm'."""
    cleaned = text.strip().upper().replace(".", "")
    for fmt in ("%H:%M", "%I:%M %p", "%I:%M%p", "%I %p", "%I%p"):
        try:
            return datetime.strptime(cleaned, fmt).time()
        except ValueError:
            continue
    return None


def _in_part_of_day(slot: Slot, part_of_day: str | None) -> bool:
    window = PARTS_OF_DAY.get((part_of_day or "").lower())
    return window is None or window[0] <= slot.time < window[1]


def check_slot(
    requested_date: str,
    requested_time: str | None,
    services: list[Service],
    paths: DataPaths | None = None,
    today: date | None = None,
    part_of_day: str | None = None,
) -> AvailabilityResult:
    """Check a requested date (and optional time) and explain the outcome.

    When the request can't be met, `options` lists real free slots that
    fit the services — same day first, then the rest.
    """
    today = today or date.today()
    duration = total_duration_minutes(services)
    all_free = [s for s in find_available_slots(services, paths=paths) if s.date >= today]

    def fail(status: str, message: str, slot: Slot | None = None) -> AvailabilityResult:
        same_day_first = sorted(all_free, key=lambda s: (s.date != wanted_date, s.date, s.time))
        return AvailabilityResult(status, message, slot, same_day_first[:5])

    wanted_date = parse_date(requested_date)
    if wanted_date is None:
        return fail("invalid_date", f"'{requested_date}' is not a valid date.")
    if wanted_date < today:
        return fail("past_date", f"{wanted_date:%d %b %Y} is in the past.")
    weekday = WEEKDAYS[wanted_date.weekday()]
    if get_opening_hours(paths)[weekday] is None:
        return fail("closed_day", f"We are closed on {weekday}s.")

    slots_that_day = [s for s in load_slots(paths) if s.date == wanted_date]
    if not slots_that_day:
        return fail("no_slots_on_date", f"There are no appointment slots on {wanted_date:%a %d %b %Y}.")
    if requested_time is None:
        free = [s for s in all_free if s.date == wanted_date and _in_part_of_day(s, part_of_day)]
        if free:
            return AvailabilityResult("available", f"Free slots on {wanted_date:%a %d %b}:", None, free)
        when = f"{wanted_date:%a %d %b}" + (f" {part_of_day}" if part_of_day else "")
        fit = " that fit this service" if services else ""
        return fail("taken", f"There are no free slots on {when}{fit}.")

    wanted_time = parse_time(requested_time)
    slot = next((s for s in slots_that_day if s.time == wanted_time), None)
    if slot is None:
        return fail("no_slot_at_time", f"There is no slot at {requested_time} on {wanted_date:%a %d %b}.")
    if not slot.available:
        return fail("taken", f"The {slot.label()} slot is already booked.", slot)
    if not fits_before_closing(slot, duration, paths):
        end = format_time(appointment_end(slot, duration))
        return fail("ends_after_closing", f"Starting at {format_time(slot.time)}, the work would finish at {end}, after closing.", slot)
    conflict = first_conflict(slot, duration, busy_periods(paths))
    if conflict:
        end = format_time(appointment_end(slot, duration))
        return fail("overlaps_booking", f"Starting at {format_time(slot.time)}, the work would run until {end}, "
                                        f"but another appointment starts at {format_time(conflict.time())}.", slot)
    return AvailabilityResult("available", f"{slot.label()} is available.", slot)


def resolve_services(names: list[str], paths: DataPaths | None = None) -> tuple[list[Service], list[str]]:
    """Split customer wording into (official services, names we don't offer)."""
    found: list[Service] = []
    unknown: list[str] = []
    for name in names:
        service = find_service(name, paths)
        if service is None:
            unknown.append(name)
        elif service not in found:
            found.append(service)
    return found, unknown


def search_availability(
    service_names: list[str] | None = None,
    requested_date: str | None = None,
    requested_time: str | None = None,
    part_of_day: str | None = None,
    paths: DataPaths | None = None,
    today: date | None = None,
) -> AvailabilityResult:
    """One entry point for every availability question.

    - date + time  -> is that exact slot bookable?
    - date only    -> free slots that day
    - no date      -> earliest free slots
    Always filtered to slots the requested services fit into.
    """
    services, unknown = resolve_services(service_names or [], paths)
    if unknown:
        return AvailabilityResult("unknown_service", f"We don't offer: {', '.join(unknown)}.")
    if requested_date:
        return check_slot(requested_date, requested_time, services, paths, today, part_of_day)

    today = today or date.today()
    free = [s for s in find_available_slots(services, paths=paths)
            if s.date >= today and _in_part_of_day(s, part_of_day)]
    if free:
        return AvailabilityResult("available", "Earliest free slots:", None, free[:5])
    return AvailabilityResult("none_free", "There are no free slots matching that request.")


# =====================================================================
# 3. Validation
# =====================================================================

REQUIRED_FIELDS = ["customer_name", "phone", "vehicle", "services", "slot_id"]


@dataclass
class BookingRequest:
    customer_name: str | None = None
    phone: str | None = None
    vehicle: str | None = None  # make and model, e.g. "Honda City"
    services: list[str] = field(default_factory=list)
    slot_id: str | None = None
    loaner_requested: bool = False


@dataclass
class ValidationResult:
    is_valid: bool
    missing: list[str]  # required fields not provided, in asking order
    errors: dict[str, str]  # field -> problem
    services: list[Service] = field(default_factory=list)
    slot: Slot | None = None
    total_price_inr: int = 0
    total_minutes: int = 0


def normalize_phone(raw: str) -> str | None:
    """Indian mobile number (assumption A7) -> 10 digits, or None if invalid.

    Accepts '98765 43210', '+91-9876543210', '09876543210'.
    """
    digits = re.sub(r"[\s\-()]", "", raw or "")
    digits = re.sub(r"^(\+91|91(?=\d{10}$)|0(?=\d{10}$))", "", digits)
    return digits if re.fullmatch(r"[6-9]\d{9}", digits) else None


def is_valid_name(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z .'-]{1,59}", (name or "").strip()))


def loaner_eligible(services: list[Service]) -> bool:
    """KB: free loaners only for services longer than 2 hours (per service — see README A5)."""
    return any(s.duration_minutes > LOANER_MIN_SERVICE_MINUTES for s in services)


def validate_booking(request: BookingRequest, paths: DataPaths | None = None) -> ValidationResult:
    """Check every field of a booking request. Never raises for bad input."""
    missing = [f for f in REQUIRED_FIELDS if not getattr(request, f)]
    errors: dict[str, str] = {}

    if request.customer_name and not is_valid_name(request.customer_name):
        errors["customer_name"] = "Please give a name using letters only."
    if request.phone and normalize_phone(request.phone) is None:
        errors["phone"] = "Please give a valid 10-digit Indian mobile number."
    if request.vehicle and not (2 <= len(request.vehicle.strip()) <= 60):
        errors["vehicle"] = "Please give the car's make and model, e.g. 'Honda City'."

    services, unknown = resolve_services(request.services, paths)
    if unknown:
        errors["services"] = f"We don't offer: {', '.join(unknown)}."

    slot = None
    if request.slot_id:
        slot = next((s for s in load_slots(paths) if s.id == request.slot_id), None)
        if slot is None:
            errors["slot_id"] = "That appointment slot doesn't exist."
        elif not slot.available:
            errors["slot_id"] = "That slot has already been booked."
        elif services and not fits_before_closing(slot, total_duration_minutes(services), paths):
            errors["slot_id"] = "The service would finish after closing time in that slot."
        elif services and first_conflict(slot, total_duration_minutes(services), busy_periods(paths)):
            errors["slot_id"] = "The service would run into another appointment in that slot."

    if request.loaner_requested and services and not loaner_eligible(services):
        errors["loaner_requested"] = "Free loaner cars are only for services longer than 2 hours."

    return ValidationResult(
        is_valid=not missing and not errors,
        missing=missing,
        errors=errors,
        services=services,
        slot=slot,
        total_price_inr=sum(s.price_inr for s in services),
        total_minutes=total_duration_minutes(services),
    )


def booking_fingerprint(request: BookingRequest, paths: DataPaths | None = None) -> str:
    """A hash of every booking detail the customer is asked to confirm.

    The summary stores this value. At confirmation time we recompute it: if
    anything changed since the summary (service, slot, phone...), the hashes
    differ and the old "yes" no longer counts.
    """
    services, unknown = resolve_services(request.services, paths)
    canonical = {
        "name": (request.customer_name or "").strip().lower(),
        "phone": normalize_phone(request.phone or "") or request.phone,
        "vehicle": (request.vehicle or "").strip().lower(),
        "services": sorted([s.name for s in services] + unknown),
        "slot_id": request.slot_id,
        "loaner": bool(request.loaner_requested),
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


# =====================================================================
# 4. Booking creation (atomic, locked)
# =====================================================================

@dataclass
class BookingResult:
    success: bool
    status: str  # created | invalid | slot_taken | duplicate | busy | storage_error
    message: str
    booking: dict | None = None
    alternatives: list[Slot] = field(default_factory=list)


def generate_booking_reference(existing: set[str]) -> str:
    """e.g. 'GM-7K2QX9'. Random (not sequential) so references can't be guessed."""
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O/1/I confusion
    while True:
        reference = "GM-" + "".join(secrets.choice(alphabet) for _ in range(6))
        if reference not in existing:
            return reference


def _atomic_write_json(path: Path, data: dict) -> None:
    """Write to a temp file in the same folder, then rename over the target.

    os.replace is atomic: readers see either the old file or the new one,
    never a half-written file.
    """
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _is_duplicate(bookings: list[dict], phone: str, vehicle: str, slot: Slot) -> bool:
    """Same phone + same car + same day = the customer already booked (assumption A9)."""
    return any(
        b.get("status") == "confirmed"
        and b["phone"] == phone
        and b["vehicle"].lower() == vehicle.lower()
        and b["date"] == slot.date.isoformat()
        for b in bookings
    )


def create_booking(request: BookingRequest, paths: DataPaths | None = None) -> BookingResult:
    """Validate, then save the booking and mark the slot taken — all under one lock.

    Steps (all inside the lock, so two customers can't interleave):
      1. Re-read files and re-validate (the slot may have been taken since the summary).
      2. Reject duplicates.
      3. Write bookings.json FIRST, then slots.json.
         Why this order? load_slots() treats a slot as taken if EITHER file says so
         (a booking also blocks every slot inside its start–end time).
         So even if the process dies between the two writes, the slot is
         never double-booked. If writing slots.json fails, we roll back bookings.json.
    """
    p = _paths(paths)
    try:
        with FileLock(p.lock, timeout=LOCK_TIMEOUT_SECONDS):
            return _create_booking_locked(request, p)
    except Timeout:
        return BookingResult(False, "busy", "The booking system is busy. Please try again in a moment.")


def _create_booking_locked(request: BookingRequest, p: DataPaths) -> BookingResult:
    validation = validate_booking(request, p)
    if not validation.is_valid:
        services = validation.services or None
        if "slot_id" in validation.errors and validation.slot:  # taken, or now clashing with another booking
            return BookingResult(False, "slot_taken", validation.errors["slot_id"],
                                 alternatives=find_available_slots(services, paths=p)[:5])
        problems = "; ".join(validation.errors.values()) or f"Missing: {', '.join(validation.missing)}"
        return BookingResult(False, "invalid", problems)

    slot, phone = validation.slot, normalize_phone(request.phone)
    vehicle = request.vehicle.strip()
    old_bookings = _read_json(p.bookings)
    if _is_duplicate(old_bookings["bookings"], phone, vehicle, slot):
        return BookingResult(False, "duplicate", f"There is already a booking for this {vehicle} on {slot.date:%d %b}.")

    booking = {
        "reference": generate_booking_reference({b["reference"] for b in old_bookings["bookings"]}),
        "status": "confirmed",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "customer_name": request.customer_name.strip(),
        "phone": phone,
        "vehicle": vehicle,
        "services": [s.name for s in validation.services],
        "slot_id": slot.id,
        "date": slot.date.isoformat(),
        "start_time": slot.time.strftime("%H:%M"),
        "end_time": appointment_end(slot, validation.total_minutes).strftime("%H:%M"),
        "total_price_inr": validation.total_price_inr,
        "total_duration_minutes": validation.total_minutes,
        "loaner_requested": request.loaner_requested,
    }
    new_bookings = {**old_bookings, "bookings": [*old_bookings["bookings"], booking]}
    # Mark the chosen slot AND any later slot this appointment runs over (single bay).
    start, end = booking["start_time"], booking["end_time"]
    covered = {s["id"] for s in _read_json(p.slots)["slots"]
               if s["date"] == booking["date"] and start <= s["time"] < end}
    slots_data = _read_json(p.slots)
    new_slots = {**slots_data, "slots": [
        {**s, "available": False} if s["id"] in covered else s for s in slots_data["slots"]
    ]}

    try:
        _atomic_write_json(p.bookings, new_bookings)
    except OSError:
        return BookingResult(False, "storage_error", "Sorry, we couldn't save your booking. Nothing was booked.")
    try:
        _atomic_write_json(p.slots, new_slots)
    except OSError:
        _atomic_write_json(p.bookings, old_bookings)  # roll back: remove the booking we just added
        return BookingResult(False, "storage_error", "Sorry, we couldn't save your booking. Nothing was booked.")

    return BookingResult(True, "created", f"Booking confirmed. Reference: {booking['reference']}", booking)


# =====================================================================
# 5. Booking cancellation
# =====================================================================

REFERENCE_PATTERN = re.compile(r"GM-[A-Z0-9]{6}")


def get_cancellation_policy(paths: DataPaths | None = None) -> tuple[int, int]:
    """(free-cancellation window in hours, late-cancellation charge in ₹), parsed from the KB.

    '- Free cancellation up to 4 hours before the appointment.'  -> 4
    '- Cancellations within 4 hours or no-shows are charged ₹300.' -> 300
    """
    kb_text = _paths(paths).knowledge_base.read_text(encoding="utf-8")
    section = _kb_section(kb_text, "Cancellation Policy")
    hours = re.search(r"up to (\d+) hours", section)
    fee = re.search(r"₹\s?([\d,]+)", section)
    if not hours or not fee:
        raise ValueError("Could not read the cancellation policy from the knowledge base")
    return int(hours.group(1)), int(fee.group(1).replace(",", ""))


def _appointment_start(booking: dict) -> datetime:
    return datetime.fromisoformat(f"{booking['date']}T{booking['start_time']}")


def find_booking(reference: str, phone: str, paths: DataPaths | None = None) -> dict | None:
    """The confirmed booking with this reference, only if the phone number matches too.

    Both are required on purpose: there is no login, so a reference alone (or a
    phone number alone) must not be enough to see or cancel someone's booking.
    """
    wanted_ref = (reference or "").strip().upper()
    wanted_phone = normalize_phone(phone or "")
    if not REFERENCE_PATTERN.fullmatch(wanted_ref) or not wanted_phone:
        return None
    return next((b for b in _confirmed_bookings(_paths(paths))
                 if b["reference"] == wanted_ref and b["phone"] == wanted_phone), None)


def cancellation_fee(booking: dict, now: datetime, paths: DataPaths | None = None) -> int:
    """₹0 if cancelled at least `free_hours` before the appointment, otherwise the KB charge."""
    free_hours, fee = get_cancellation_policy(paths)
    return 0 if _appointment_start(booking) - now >= timedelta(hours=free_hours) else fee


@dataclass
class CancelResult:
    success: bool
    status: str  # cancelled | not_found | already_started | busy | storage_error
    message: str
    booking: dict | None = None
    fee_inr: int = 0


def cancel_booking(reference: str, phone: str, paths: DataPaths | None = None,
                   now: datetime | None = None) -> CancelResult:
    """Cancel a confirmed booking and free its slot(s) — under the same lock as create_booking.

    The booking record is kept with status "cancelled" (an audit trail), never deleted.
    Write order mirrors create_booking: bookings.json first, then slots.json, with a
    rollback if the second write fails. If the process dies in between, the slot just
    stays marked taken a little longer — never double-booked.
    """
    p = _paths(paths)
    now = now or datetime.now()
    try:
        with FileLock(p.lock, timeout=LOCK_TIMEOUT_SECONDS):
            return _cancel_booking_locked(reference, phone, p, now)
    except Timeout:
        return CancelResult(False, "busy", "The booking system is busy. Please try again in a moment.")


def _cancel_booking_locked(reference: str, phone: str, p: DataPaths, now: datetime) -> CancelResult:
    booking = find_booking(reference, phone, p)  # re-read inside the lock
    if booking is None:
        return CancelResult(False, "not_found", "I couldn't find a confirmed booking with that reference and phone number.")
    if _appointment_start(booking) <= now:
        return CancelResult(False, "already_started", "That appointment has already started or passed, so it can't be cancelled here.")
    fee = cancellation_fee(booking, now, p)

    old_bookings = _read_json(p.bookings)
    cancelled = {**booking, "status": "cancelled", "cancelled_at": now.isoformat(timespec="seconds"),
                 "cancellation_fee_inr": fee}
    new_bookings = {**old_bookings, "bookings": [
        cancelled if b["reference"] == booking["reference"] else b for b in old_bookings["bookings"]]}

    # Reopen the slots this booking occupied (its own slot + any it ran over), unless
    # another confirmed booking still covers them. Slots that were taken in the original
    # data can't be inside a booking's time (create_booking forbids overlaps), so they stay taken.
    still_busy = [(_appointment_start(b), datetime.fromisoformat(f"{b['date']}T{b['end_time']}"))
                  for b in _confirmed_bookings(p) if b["reference"] != booking["reference"]]
    slots_data = _read_json(p.slots)

    def reopen(slot: dict) -> bool:
        start = datetime.fromisoformat(f"{slot['date']}T{slot['time']}")
        covered = slot["date"] == booking["date"] and booking["start_time"] <= slot["time"] < booking["end_time"]
        return covered and not any(b_start <= start < b_end for b_start, b_end in still_busy)

    new_slots = {**slots_data, "slots": [{**s, "available": True} if reopen(s) else s for s in slots_data["slots"]]}

    try:
        _atomic_write_json(p.bookings, new_bookings)
    except OSError:
        return CancelResult(False, "storage_error", "Sorry, we couldn't cancel your booking right now. It is still active.")
    try:
        _atomic_write_json(p.slots, new_slots)
    except OSError:
        _atomic_write_json(p.bookings, old_bookings)  # roll back: the booking is active again
        return CancelResult(False, "storage_error", "Sorry, we couldn't cancel your booking right now. It is still active.")

    return CancelResult(True, "cancelled", f"Booking {booking['reference']} has been cancelled.", cancelled, fee)
