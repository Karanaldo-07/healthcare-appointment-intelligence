"""Exercise the running container from the host using only the standard library."""

import json
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def verify(port):
    def request(path, body=None):
        req = Request(
            f"http://127.0.0.1:{port}" + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        with urlopen(req, timeout=15) as response:
            if response.headers.get_content_type() == "application/json":
                return json.load(response)
            return response.read()

    deadline = time.monotonic() + 600
    while True:
        try:
            report = request("/report")
            break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(3)
    assert b"<html" in request("/").lower()
    assert len(request("/plotly.js")) > 100000
    holdout = report["test"]
    assert report["n"] == 110522 and report["missed"] == 22314
    assert sum(report["sizes"]) == report["n"]
    assert sum(day["booked"] for day in report["daily"]) == holdout["n"] == 26451
    assert 0 <= holdout["brier"] <= 1 and 0 <= holdout["ap"] <= 1
    path = "/predict"
    slot = dict(lead_days=10, weekday=2, booking_hour=9)
    same_day = dict(slot, lead_days=0)
    results = [request(path, x) for x in (slot, same_day)]
    for r in results:
        assert 0 <= r["probability"] <= 1
        assert isinstance(r["review"], bool) and set(r["differences"]) == set(slot)
    assert request("/batch", [slot, same_day]) == results
    invalid = dict(slot, lead_days=-1)
    print(
        "Appointment holdout, single and batch scoring verified",
        holdout["n"],
        "AP",
        holdout["ap"],
        "Brier",
        holdout["brier"],
    )
    try:
        request(path, invalid)
    except HTTPError as err:
        assert err.code == 422
    else:
        raise AssertionError("Invalid score request was accepted")
    print("Dashboard, Plotly and rejection of invalid input verified")


if __name__ == "__main__":
    verify(int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
