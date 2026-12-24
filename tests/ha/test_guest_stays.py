"""More hot water while guests stay, without anybody having to think of it."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

import pytest
from homeassistant.core import HomeAssistant, SupportsResponse
from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util
from test_tank_tracker import _CAPACITY, _TANK_LOAD, _sensor_id, _setup, _tank_sid

from custom_components.load_need_predictor.tank_model import initial_state

_CALENDAR = "calendar.guests"


def local(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=dt_util.get_default_time_zone())


class Calendar:
    """A guests calendar as Home Assistant shows it: one entity and a list of events."""

    def __init__(self, hass: HomeAssistant, *visits: tuple[str, str]) -> None:
        self.hass = hass
        self.visits = [(local(start), local(end)) for start, end in visits]
        self.fails = False
        self.answers = asyncio.Event()  # cleared: accepts the question and says nothing
        self.answers.set()
        self.reads = 0
        hass.services.async_register(
            "calendar", "get_events", self._get_events, supports_response=SupportsResponse.ONLY
        )
        self.show()

    async def _get_events(self, call):
        self.reads += 1
        await self.answers.wait()
        if self.fails:
            raise HomeAssistantError("calendar broken")
        start, end = (
            dt_util.parse_datetime(call.data[f"{key}_date_time"]) for key in ("start", "end")
        )
        events = [
            {"start": a.isoformat(), "end": b.isoformat(), "summary": "Visit"}
            for a, b in self.visits
            if a < end and b > start
        ]
        return {_CALENDAR: {"events": events}}

    def show(self) -> None:
        """The entity only shows the visit in progress or the next one."""
        now = dt_util.now()
        coming = sorted(visit for visit in self.visits if visit[1] > now)
        on = bool(coming) and coming[0][0] <= now
        start = coming[0][0].strftime("%Y-%m-%d %H:%M:%S") if coming else None
        self.hass.states.async_set(_CALENDAR, "on" if on else "off", {"start_time": start})


@pytest.fixture
def silent_calendar(hass: HomeAssistant):
    """Lets a silent calendar speak again at the end, or Home Assistant can't stop."""
    calendar = Calendar(hass, ("2026-12-12 18:00", "2026-12-14 12:00"))
    yield calendar
    calendar.answers.set()


@pytest.fixture(autouse=True)
async def helsinki(hass: HomeAssistant, freezer) -> None:
    await hass.config.async_set_time_zone("Europe/Helsinki")
    freezer.move_to(local("2026-12-10 12:00"))


async def _start(hass: HomeAssistant, **load):
    entry = await _setup(hass, [{**_TANK_LOAD, "guests_calendar_entity": _CALENDAR, **load}])
    sid = _tank_sid(entry)
    now = dt_util.utcnow().isoformat()
    tank = initial_state(_CAPACITY)
    entry.runtime_data.load.tanks[sid] = type(tank)(
        **{**tank.__dict__, "calibrated": True, "last_anchor_iso": now, "last_tick_iso": now}
    )
    return entry, sid


async def _showers(hass: HomeAssistant, entry, sid) -> int:
    """What the scheduler reads after the next two ticks (the first may read the calendar)."""
    for _ in range(2):
        await entry.runtime_data.tank.async_tick()
        await hass.async_block_till_done(wait_background_tasks=True)
    state = hass.states.get(_sensor_id(hass, sid, "tank_soc"))
    return state.attributes["reserve_forecast"]["showers"]


async def test_an_evening_and_the_night_after_it_as_two_entries(
    hass: HomeAssistant, freezer
) -> None:
    """The calendar's entity shows the evening until it is over, and hides the stay."""
    calendar = Calendar(
        hass,
        ("2026-12-12 16:00", "2026-12-12 21:00"),
        ("2026-12-12 21:00", "2026-12-13 12:00"),
    )
    entry, sid = await _start(hass)

    seen = {}
    for moment in (
        "2026-12-11 20:55",
        "2026-12-11 21:00",  # a day before they stay: a whole night of cheap hours is left
        "2026-12-12 17:00",
        "2026-12-13 11:59",
        "2026-12-13 12:00",
    ):
        freezer.move_to(local(moment))
        calendar.show()
        seen[moment[8:]] = await _showers(hass, entry, sid)

    assert seen == {"11 20:55": 2, "11 21:00": 4, "12 17:00": 4, "13 11:59": 4, "13 12:00": 2}


async def test_an_evening_visit_changes_nothing(hass: HomeAssistant, freezer) -> None:
    calendar = Calendar(hass, ("2026-12-21 17:00", "2026-12-21 23:00"))
    entry, sid = await _start(hass)
    for moment in ("2026-12-21 08:00", "2026-12-21 20:00"):
        freezer.move_to(local(moment))
        calendar.show()
        assert await _showers(hass, entry, sid) == 2


async def test_the_sensor_shows_the_stay_it_knows_of(hass: HomeAssistant, freezer) -> None:
    Calendar(hass, ("2026-12-15 18:00", "2026-12-17 12:00"))
    entry, sid = await _start(hass)
    assert await _showers(hass, entry, sid) == 2
    shown = hass.states.get(_sensor_id(hass, sid, "tank_soc")).attributes["guest_stay"]
    assert datetime.fromisoformat(shown["start"]) == local("2026-12-15 18:00")
    assert datetime.fromisoformat(shown["end"]) == local("2026-12-17 12:00")


async def test_a_visit_that_is_entered_or_cancelled_late_counts_within_a_minute(
    hass: HomeAssistant, freezer
) -> None:
    calendar = Calendar(hass)
    entry, sid = await _start(hass)
    assert await _showers(hass, entry, sid) == 2

    calendar.visits = [(local("2026-12-10 18:00"), local("2026-12-11 12:00"))]
    calendar.show()
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=1))
    assert await _showers(hass, entry, sid) == 4

    calendar.visits = []
    calendar.show()
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=1))
    assert await _showers(hass, entry, sid) == 2


async def test_a_change_further_ahead_is_found_within_the_hour(
    hass: HomeAssistant, freezer
) -> None:
    """The entity shows only the next visit, so it says nothing about the one after it."""
    calendar = Calendar(hass, ("2026-12-10 13:00", "2026-12-10 20:00"))
    entry, sid = await _start(hass)
    assert await _showers(hass, entry, sid) == 2
    reads = calendar.reads

    calendar.visits.append((local("2026-12-10 21:00"), local("2026-12-11 12:00")))
    freezer.tick(timedelta(minutes=30))
    assert await _showers(hass, entry, sid) == 2
    assert calendar.reads == reads
    freezer.tick(timedelta(minutes=31))
    assert await _showers(hass, entry, sid) == 4


@pytest.mark.parametrize("silent", [False, True])
async def test_a_failing_calendar_neither_forgets_the_guests_nor_stops_the_tank(
    hass: HomeAssistant, freezer, silent_calendar, silent
) -> None:
    calendar = silent_calendar
    entry, sid = await _start(hass)
    assert await _showers(hass, entry, sid) == 2

    if silent:
        calendar.answers.clear()
    calendar.fails = True
    reads = calendar.reads
    for moment, showers in (("2026-12-12 19:00", 4), ("2026-12-14 12:01", 2)):
        freezer.move_to(local(moment))
        for _ in range(3):
            await entry.runtime_data.tank.async_tick()
            await asyncio.sleep(0)
        state = hass.states.get(_sensor_id(hass, sid, "tank_soc"))
        forecast = state.attributes["reserve_forecast"]
        assert forecast["showers"] == showers
        assert forecast["generated_at"] == dt_util.utcnow().isoformat()
    assert calendar.reads > reads


async def test_a_restart_during_the_stay_with_the_calendar_not_loaded_yet(
    hass: HomeAssistant, freezer, caplog
) -> None:
    calendar = Calendar(hass, ("2026-12-10 18:00", "2026-12-12 12:00"))
    entry, sid = await _start(hass)
    assert await _showers(hass, entry, sid) == 4

    hass.states.async_remove(_CALENDAR)
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=1))
    reads = calendar.reads
    assert await _showers(hass, entry, sid) == 4
    assert calendar.reads == reads  # a missing entity would only fill the log
    assert "Referenced entities" not in caplog.text

    calendar.visits = []  # and once it is there, it is asked again
    calendar.show()
    await hass.async_block_till_done()
    freezer.tick(timedelta(minutes=1))
    assert await _showers(hass, entry, sid) == 2


async def test_it_can_be_switched_off_and_needs_a_calendar(hass: HomeAssistant, freezer) -> None:
    Calendar(hass, ("2026-12-10 08:00", "2026-12-12 12:00"))
    entry, sid = await _start(hass, reserve_guest_showers=0)
    assert await _showers(hass, entry, sid) == 2

    load = entry.subentries[sid]
    data = {k: v for k, v in load.data.items() if k != "guests_calendar_entity"}
    hass.config_entries.async_update_subentry(
        entry, load, data={**data, "reserve_guest_showers": 2}
    )
    await hass.async_block_till_done()
    assert await _showers(hass, entry, sid) == 2
