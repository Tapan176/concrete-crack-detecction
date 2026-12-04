// Crack Monitor sensor node for NodeMCU (ESP8266).
//
// NOT TESTED ON HARDWARE and not yet compiled. Treat it as a starting point.
//
// Sends load (HX711 load cell), temperature and humidity (DHT22) to
// POST /api/sensor once per second. The server stamps each reading on arrival
// and attaches it to the running live session, or else the newest active test.
//
// Libraries (Arduino Library Manager): "DHT sensor library" by Adafruit,
// "HX711 Arduino Library" by Bogdan Necula, and the ESP8266 board package.
//
// Copy secrets.example.h to secrets.h and fill it in. The traffic is plain
// HTTP, so use a lab network you trust.

#include <DHT.h>
#include <ESP8266HTTPClient.h>
#include <ESP8266WiFi.h>
#include <HX711.h>

#include "secrets.h"

const uint8_t DHT_PIN = D2;
const uint8_t HX711_DATA_PIN = D5;
const uint8_t HX711_CLOCK_PIN = D6;

// Raw HX711 counts per kN. Calibrate with a known load before any real test.
const float COUNTS_PER_KN = 1000.0;

const unsigned long SEND_EVERY_MS = 1000;

DHT dht(DHT_PIN, DHT22);
HX711 scale;
unsigned long lastSent = 0;

void setup() {
  Serial.begin(115200);
  dht.begin();
  scale.begin(HX711_DATA_PIN, HX711_CLOCK_PIN);
  scale.set_scale(COUNTS_PER_KN);
  if (scale.wait_ready_timeout(2000)) {
    scale.tare();  // power on with the beam unloaded
  }
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
}

// Append "key":value to a JSON object, skipping sensors that did not answer.
void addField(String &json, const char *key, float value) {
  if (isnan(value)) return;
  if (json.length() > 1) json += ',';
  json += '"';
  json += key;
  json += "\":";
  json += String(value, 3);
}

void loop() {
  if (millis() - lastSent < SEND_EVERY_MS) return;
  lastSent = millis();
  if (WiFi.status() != WL_CONNECTED) return;

  String json = "{";
  if (scale.wait_ready_timeout(500)) {
    addField(json, "load_kn", scale.get_units(5));
  }
  // the DHT22 returns NaN when read faster than every two seconds
  addField(json, "temperature_c", dht.readTemperature());
  addField(json, "humidity_pct", dht.readHumidity());
  json += '}';
  if (json.length() <= 2) return;

  WiFiClient client;
  HTTPClient http;
  if (!http.begin(client, SERVER_URL)) return;
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-API-Key", API_KEY);
  int status = http.POST(json);
  if (status != 201) {
    Serial.printf("send failed: %d\n", status);
  }
  http.end();
}
