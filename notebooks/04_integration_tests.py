"""
Phase 9: Integration Test Harness
------------------------------------
Runs the ACTUAL Flask server (not the test client) in a background
thread, then fires real HTTP requests at it over the network stack --
the same path a browser's fetch() call takes. This is a stronger proof
of integration than Flask's test client, which bypasses networking
entirely.
"""

import json
import threading
import time
import urllib.request
import urllib.error

from app import create_app

app = create_app()

def run_server():
    app.run(host="127.0.0.1", port=5050, debug=False, use_reloader=False)

server_thread = threading.Thread(target=run_server, daemon=True)
server_thread.start()
time.sleep(1.5)  # give the server a moment to bind the port

BASE_URL = "http://127.0.0.1:5050"


def request(method, path, payload=None, headers=None):
    url = BASE_URL + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, resp.headers.get("Content-Type", ""), body
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        return e.code, e.headers.get("Content-Type", ""), body


# The exact payload a user gets if they submit the form WITHOUT
# changing any default value -- taken directly from index.html's
# selected/value attributes.
DEFAULT_FORM_PAYLOAD = {
    "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "LE3", "Pstatus": "T",
    "Medu": 2, "Fedu": 2, "Mjob": "at_home", "Fjob": "other", "guardian": "mother", "reason": "course",
    "traveltime": 2, "studytime": 2, "failures": 0, "absences": 4,
    "schoolsup": "no", "famsup": "yes", "paid": "no", "activities": "yes",
    "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "no",
    "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1, "Walc": 1, "health": 4,
}

print("=" * 70)
print("TEST 1: GET / (homepage)")
print("=" * 70)
status, ctype, body = request("GET", "/")
print(f"Status: {status} | Content-Type: {ctype} | Body length: {len(body)}")

print("\n" + "=" * 70)
print("TEST 2: GET /static/css/style.css")
print("=" * 70)
status, ctype, body = request("GET", "/static/css/style.css")
print(f"Status: {status} | Content-Type: {ctype} | Body length: {len(body)}")

print("\n" + "=" * 70)
print("TEST 3: GET /static/js/script.js")
print("=" * 70)
status, ctype, body = request("GET", "/static/js/script.js")
print(f"Status: {status} | Content-Type: {ctype} | Body length: {len(body)}")

print("\n" + "=" * 70)
print("TEST 4: POST /predict with exact default form payload")
print("=" * 70)
status, ctype, body = request(
    "POST", "/predict", DEFAULT_FORM_PAYLOAD, {"Content-Type": "application/json"}
)
print(f"Status: {status} | Content-Type: {ctype}")
print(f"Body: {body}")

print("\n" + "=" * 70)
print("TEST 5: POST /predict with boundary values (max ranges)")
print("=" * 70)
boundary_payload = dict(DEFAULT_FORM_PAYLOAD)
boundary_payload.update({"age": 22, "failures": 3, "absences": 100, "Dalc": 5, "Walc": 5})
status, ctype, body = request(
    "POST", "/predict", boundary_payload, {"Content-Type": "application/json"}
)
print(f"Status: {status}")
print(f"Body: {body}")

print("\n" + "=" * 70)
print("TEST 6: POST /predict with missing fields")
print("=" * 70)
status, ctype, body = request(
    "POST", "/predict", {"sex": "F"}, {"Content-Type": "application/json"}
)
print(f"Status: {status}")
print(f"Body: {body}")

print("\n" + "=" * 70)
print("TEST 7: POST /predict with invalid category")
print("=" * 70)
bad_payload = dict(DEFAULT_FORM_PAYLOAD)
bad_payload["Mjob"] = "astronaut"
status, ctype, body = request(
    "POST", "/predict", bad_payload, {"Content-Type": "application/json"}
)
print(f"Status: {status}")
print(f"Body: {body}")

print("\n" + "=" * 70)
print("TEST 8: POST /predict with out-of-range numeric value")
print("=" * 70)
bad_payload2 = dict(DEFAULT_FORM_PAYLOAD)
bad_payload2["absences"] = 500
status, ctype, body = request(
    "POST", "/predict", bad_payload2, {"Content-Type": "application/json"}
)
print(f"Status: {status}")
print(f"Body: {body}")

print("\n" + "=" * 70)
print("TEST 9: POST /predict with malformed JSON body")
print("=" * 70)
req = urllib.request.Request(
    BASE_URL + "/predict",
    data=b"{not valid json!!",
    method="POST",
    headers={"Content-Type": "application/json"},
)
try:
    urllib.request.urlopen(req)
except urllib.error.HTTPError as e:
    print(f"Status: {e.code}")
    print(f"Body: {e.read().decode('utf-8')}")

print("\n" + "=" * 70)
print("TEST 10: POST /predict with wrong Content-Type (form-encoded, not JSON)")
print("=" * 70)
req = urllib.request.Request(
    BASE_URL + "/predict",
    data=b"sex=F&age=17",
    method="POST",
    headers={"Content-Type": "application/x-www-form-urlencoded"},
)
try:
    with urllib.request.urlopen(req) as resp:
        print(f"Status: {resp.status} | Body: {resp.read().decode('utf-8')}")
except urllib.error.HTTPError as e:
    print(f"Status: {e.code}")
    print(f"Body: {e.read().decode('utf-8')}")

print("\n" + "=" * 70)
print("TEST 11: GET /predict (wrong HTTP method)")
print("=" * 70)
status, ctype, body = request("GET", "/predict")
print(f"Status: {status}")
print(f"Body: {body}")

print("\n" + "=" * 70)
print("TEST 12: GET /this-route-does-not-exist")
print("=" * 70)
status, ctype, body = request("GET", "/this-route-does-not-exist")
print(f"Status: {status}")
print(f"Body: {body}")

print("\n" + "=" * 70)
print("TEST 13: All Mjob/Fjob/reason/guardian category values")
print("=" * 70)
for field, values in [
    ("Mjob", ["teacher", "health", "services", "at_home", "other"]),
    ("Fjob", ["teacher", "health", "services", "at_home", "other"]),
    ("reason", ["home", "reputation", "course", "other"]),
    ("guardian", ["mother", "father", "other"]),
]:
    for value in values:
        payload = dict(DEFAULT_FORM_PAYLOAD)
        payload[field] = value
        status, ctype, body = request("POST", "/predict", payload, {"Content-Type": "application/json"})
        result = json.loads(body)
        print(f"{field}={value:12s} -> status {status}, grade={result.get('predicted_grade', result.get('error'))}")

print("\nAll integration tests completed.")
