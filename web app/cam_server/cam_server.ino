// =====================================================================
// MNIST digit recognition on ESP32-CAM (AI-Thinker) — pure LAN API device
// =====================================================================
// Exposes two endpoints for a completely separate, standalone dashboard
// (index.html) to poll over the network:
//   GET /capture  -> a BMP of exactly what the model saw (28x28 grayscale)
//   GET /predict  -> the cached prediction from that same capture, as JSON
// No HTML is served here — see the previous conversation for why that
// split is the standard approach.
// =====================================================================

#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include "esp_camera.h"
#include "model_data.h"

#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>

// ---------------------------------------------------------------------
// WiFi credentials — fill these in
// ---------------------------------------------------------------------
const char* WIFI_SSID     = "HOME";
const char* WIFI_PASSWORD = "BSNL_wifi@2569";

// mDNS name -> reachable at http://esp32cam.local on most networks
// (Windows may need Bonjour installed; fall back to the IP printed on
// boot if .local doesn't resolve for you).
const char* MDNS_HOSTNAME = "esp32cam";

// ---------------------------------------------------------------------
// Quantization parameters — fill these in from your Python conversion
// notebook (interpreter.get_input_details() / get_output_details()).
// These are NOT placeholders you can leave as-is — wrong values here
// will silently produce garbage predictions.
// ---------------------------------------------------------------------
const float INPUT_SCALE       = 0.003921568859368563f;
const int   INPUT_ZERO_POINT  = -128;
const float OUTPUT_SCALE      = 0.00390625f;
const int   OUTPUT_ZERO_POINT = -128;

// ---------------------------------------------------------------------
// Model input size
// ---------------------------------------------------------------------
constexpr int MODEL_INPUT_W = 28;
constexpr int MODEL_INPUT_H = 28;

// Camera capture size — must be a supported FRAMESIZE; we downsample
// from this to MODEL_INPUT_W x MODEL_INPUT_H in software.
#define CAPTURE_FRAMESIZE FRAMESIZE_96X96
constexpr int CAPTURE_W = 96;
constexpr int CAPTURE_H = 96;

// ---------------------------------------------------------------------
// AI-Thinker ESP32-CAM pin map
// ---------------------------------------------------------------------
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

// ---------------------------------------------------------------------
// TFLite Micro globals
// ---------------------------------------------------------------------
tflite::MicroMutableOpResolver<8> resolver;

constexpr int kTensorArenaSize = 40 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input_tensor = nullptr;
TfLiteTensor* output_tensor = nullptr;

// ---------------------------------------------------------------------
// Web server + shared inference results
// ---------------------------------------------------------------------
WebServer server(80);

uint8_t downsampled_gray[MODEL_INPUT_W * MODEL_INPUT_H]; // 0-255, for display
int      last_digit       = -1;
float    last_confidence  = 0.0f;
uint32_t last_inference_ms = 0;

// =====================================================================
// Setup / loop
// =====================================================================
void setup() {
  Serial.begin(115200);
  Serial.println();

  setupCamera();
  setupModel();
  setupWiFi();
  setupMDNS();
  setupServer();
}

void loop() {
  // Nothing else in here. No delay(), no background inference — that's
  // what was blocking the webserver and causing the disconnects. Capture
  // + inference happen synchronously inside the /capture handler instead.
  server.handleClient();
}

// =====================================================================
// Camera init
// =====================================================================
void setupCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_GRAYSCALE; // single channel, matches training data
  config.frame_size = CAPTURE_FRAMESIZE;
  config.fb_count = 1;
  config.fb_location = CAMERA_FB_IN_DRAM; // 96x96 grayscale is small; DRAM is fine

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed with error 0x%x\n", err);
    while (true) { delay(1000); }
  }
  Serial.println("Camera ready.");
}

// =====================================================================
// TFLite Micro init
// =====================================================================
void setupModel() {
  resolver.AddConv2D();
  resolver.AddFullyConnected();
  resolver.AddMaxPool2D();
  resolver.AddReshape();
  resolver.AddSoftmax();
  resolver.AddStridedSlice();
  resolver.AddShape();
  resolver.AddPack();

  model = tflite::GetModel(model_int8_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema version mismatch!");
    while (true) { delay(1000); }
  }

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors() failed — try increasing kTensorArenaSize.");
    while (true) { delay(1000); }
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);
  Serial.println("Model ready.");
}

// =====================================================================
// WiFi init
// =====================================================================
void setupWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(300);
    Serial.print(".");
  }
  Serial.println();
  Serial.print("Connected. IP address: ");
  Serial.println(WiFi.localIP());
}

// =====================================================================
// mDNS init — reachable at http://esp32cam.local
// =====================================================================
void setupMDNS() {
  if (MDNS.begin(MDNS_HOSTNAME)) {
    MDNS.addService("http", "tcp", 80);
    Serial.print("mDNS active: http://");
    Serial.print(MDNS_HOSTNAME);
    Serial.println(".local");
  } else {
    Serial.println("mDNS setup failed — use the IP address above instead");
  }
}

// =====================================================================
// Downsample a CAPTURE_W x CAPTURE_H grayscale frame to
// MODEL_INPUT_W x MODEL_INPUT_H via simple box averaging.
// =====================================================================
void downsampleFrame(const uint8_t* src, uint8_t* dst) {
  for (int oy = 0; oy < MODEL_INPUT_H; oy++) {
    int y0 = (oy * CAPTURE_H) / MODEL_INPUT_H;
    int y1 = ((oy + 1) * CAPTURE_H) / MODEL_INPUT_H;
    if (y1 <= y0) y1 = y0 + 1;

    for (int ox = 0; ox < MODEL_INPUT_W; ox++) {
      int x0 = (ox * CAPTURE_W) / MODEL_INPUT_W;
      int x1 = ((ox + 1) * CAPTURE_W) / MODEL_INPUT_W;
      if (x1 <= x0) x1 = x0 + 1;

      uint32_t sum = 0;
      int count = 0;
      for (int y = y0; y < y1; y++) {
        for (int x = x0; x < x1; x++) {
          sum += src[y * CAPTURE_W + x];
          count++;
        }
      }
      dst[oy * MODEL_INPUT_W + ox] = (uint8_t)(sum / count);
    }
  }
}

// =====================================================================
// Run one capture + preprocess + inference cycle.
// Updates downsampled_gray[], last_digit, last_confidence, last_inference_ms.
// Returns true on success. Called synchronously from handleCapture(), never
// from loop() — keeps camera access single-threaded and the webserver
// responsive.
// =====================================================================
bool captureAndPredict() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("Camera capture failed.");
    return false;
  }

  downsampleFrame(fb->buf, downsampled_gray);
  esp_camera_fb_return(fb);

  // Preprocess: [0,255] -> [0,1] float -> int8 quantized, matching the
  // exact normalization used in training (X = X / 255.0).
  for (int i = 0; i < MODEL_INPUT_W * MODEL_INPUT_H; i++) {
    float normalized = downsampled_gray[i] / 255.0f;
    int32_t q = (int32_t)roundf(normalized / INPUT_SCALE) + INPUT_ZERO_POINT;
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    input_tensor->data.int8[i] = (int8_t)q;
  }

  uint32_t startMs = millis();
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Invoke() failed.");
    return false;
  }
  last_inference_ms = millis() - startMs;

  // Find argmax over the 10 output classes, dequantizing as we go.
  int best_class = -1;
  float best_score = -1e9f;
  for (int i = 0; i < 10; i++) {
    int8_t raw = output_tensor->data.int8[i];
    float dequantized = (raw - OUTPUT_ZERO_POINT) * OUTPUT_SCALE;
    if (dequantized > best_score) {
      best_score = dequantized;
      best_class = i;
    }
  }

  last_digit = best_class;
  last_confidence = best_score; // softmax output, so this is already ~probability
  return true;
}

// =====================================================================
// Build an 8-bit grayscale BMP from downsampled_gray[] for display.
// Returns a heap-allocated buffer via out_buf/out_len — caller must free().
// No JPEG library needed, and it's always a valid image — this is what
// fixes the "image never displays" problem.
// =====================================================================
void buildGrayscaleBmp(const uint8_t* pixels, int w, int h,
                        uint8_t** out_buf, size_t* out_len) {
  const int paletteEntries = 256;
  const int paletteSize = paletteEntries * 4; // BGRA per entry
  const int headerSize = 14 + 40;
  const int rowSize = ((w + 3) / 4) * 4; // pad row to multiple of 4
  const int pixelDataSize = rowSize * h;
  const int fileSize = headerSize + paletteSize + pixelDataSize;

  uint8_t* buf = (uint8_t*)malloc(fileSize);
  memset(buf, 0, fileSize);

  // --- BITMAPFILEHEADER ---
  buf[0] = 'B'; buf[1] = 'M';
  *(uint32_t*)(buf + 2)  = fileSize;
  *(uint32_t*)(buf + 10) = headerSize + paletteSize; // pixel data offset

  // --- BITMAPINFOHEADER ---
  *(uint32_t*)(buf + 14) = 40;      // header size
  *(int32_t*)(buf + 18)  = w;
  *(int32_t*)(buf + 22)  = h;
  *(uint16_t*)(buf + 26) = 1;       // planes
  *(uint16_t*)(buf + 28) = 8;       // bits per pixel
  *(uint32_t*)(buf + 34) = pixelDataSize;
  *(uint32_t*)(buf + 46) = paletteEntries;

  // --- Grayscale palette ---
  uint8_t* pal = buf + headerSize;
  for (int i = 0; i < paletteEntries; i++) {
    pal[i * 4 + 0] = i; // B
    pal[i * 4 + 1] = i; // G
    pal[i * 4 + 2] = i; // R
    pal[i * 4 + 3] = 0; // A / reserved
  }

  // --- Pixel data, bottom-up ---
  uint8_t* pixData = buf + headerSize + paletteSize;
  for (int y = 0; y < h; y++) {
    int srcRow = h - 1 - y; // BMP stores rows bottom-to-top
    memcpy(pixData + y * rowSize, pixels + srcRow * w, w);
  }

  *out_buf = buf;
  *out_len = fileSize;
}

// =====================================================================
// CORS — required because the dashboard runs on a different origin
// (a different device/tab) than the ESP32. Without this header the
// browser blocks the frontend JS from reading the response even though
// the request itself succeeds.
// =====================================================================
void addCORSHeaders() {
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.sendHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
  server.sendHeader("Access-Control-Allow-Headers", "*");
}

void handleOptions() {
  addCORSHeaders();
  server.send(204);
}

// =====================================================================
// Web server routes
// =====================================================================
void setupServer() {
  server.on("/capture", HTTP_GET, handleCapture);
  server.on("/capture", HTTP_OPTIONS, handleOptions);
  server.on("/predict", HTTP_GET, handlePredict);
  server.on("/predict", HTTP_OPTIONS, handleOptions);
  server.onNotFound(handleNotFound);
  server.begin();
  Serial.println("HTTP server started.");
}

void handleCapture() {
  Serial.println("[HTTP] GET /capture");
  addCORSHeaders();

  if (!captureAndPredict()) {
    server.send(500, "text/plain", "Capture/inference failed");
    return;
  }

  uint8_t* bmp_buf = nullptr;
  size_t bmp_len = 0;
  buildGrayscaleBmp(downsampled_gray, MODEL_INPUT_W, MODEL_INPUT_H, &bmp_buf, &bmp_len);

  server.send_P(200, "image/bmp", (const char*)bmp_buf, bmp_len);
  free(bmp_buf);
  Serial.println("[HTTP] /capture responded OK");
}

void handlePredict() {
  Serial.println("[HTTP] GET /predict");
  addCORSHeaders();
  char json[96];
  snprintf(json, sizeof(json),
           "{\"digit\":%d,\"confidence\":%.1f,\"inference_ms\":%u}",
           last_digit, last_confidence * 100.0f, last_inference_ms);
  server.send(200, "application/json", json);
  Serial.print("[HTTP] /predict responded: ");
  Serial.println(json);
}

void handleNotFound() {
  Serial.print("[HTTP] 404 for: ");
  Serial.println(server.uri());
  addCORSHeaders();
  server.send(404, "text/plain", "Not found");
}
