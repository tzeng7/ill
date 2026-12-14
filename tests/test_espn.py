"""ESPN injury feed: parsing and failure handling."""

from ncaab import espn

PAYLOAD = {"injuries": [{"id": "150", "displayName": "Duke Blue Devils", "injuries": [
    {"status": "Out", "date": "2027-01-08T15:00Z", "shortComment": "Ankle; out at least a week",
     "athlete": {"displayName": "Some Player"}},
    {"type": {"description": "Day-To-Day"}, "athlete": {"fullName": "Other Player"}},
    {"status": "Out", "athlete": {}},                                   # no name: dropped
]}]}


def test_parse():
    rows = espn.parse(PAYLOAD)
    assert rows == [
        {"team": "Duke Blue Devils", "player": "Some Player", "status": "Out",
         "detail": "Ankle; out at least a week", "date": "2027-01-08"},
        {"team": "Duke Blue Devils", "player": "Other Player", "status": "Day-To-Day", "detail": "", "date": ""},
    ]
    assert espn.parse({"injuries": []}) == [] and espn.parse({}) == []


def test_fetch_failure_returns_none():
    assert espn.fetch("http://127.0.0.1:9/nothing") is None
