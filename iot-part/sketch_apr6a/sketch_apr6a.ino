#define SERVO_PIN 27
#define FLAP_PIN  33
#define IR_PIN 26

#define TRIG_PIN 25
#define ECHO_PIN 32

#define FULL_DISTANCE 10

bool binFull = false;

int angleToDuty(int angle) {
  return map(angle, 0, 180, 1638, 7864);
}

float getDistance() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  long duration = pulseIn(ECHO_PIN, HIGH, 30000);
  return duration * 0.034 / 2;
}

bool isBinFull() {
  float d = getDistance();
  Serial.print("Distance: ");
  Serial.println(d);
  return (d > 0 && d <= FULL_DISTANCE);
}

void moveServo(int x) {
  int angle = 0;
  if (x == 1) angle = 0;
  else if (x == 2) angle = 90;
  else if (x == 3) angle = 180;

  // Main servo moves first
  ledcWrite(SERVO_PIN, angleToDuty(angle));
  Serial.print("Main servo → ");
  Serial.print(angle);
  Serial.println(" degrees");

  delay(1000);  // wait 1 sec then open flap

  // Flap opens
  ledcWrite(FLAP_PIN, angleToDuty(90));
  Serial.println("Flap opened");

  delay(2000);  // hold

  // Close flap
  ledcWrite(FLAP_PIN, angleToDuty(0));
  Serial.println("Flap closed");

  delay(500);

  // Return main servo
  ledcWrite(SERVO_PIN, angleToDuty(0));
  Serial.println("Main servo → back to 0");
}

void setup() {
  Serial.begin(115200);

  pinMode(IR_PIN, INPUT);
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  ledcAttach(SERVO_PIN, 50, 16);
  ledcAttach(FLAP_PIN,  50, 16);

  ledcWrite(SERVO_PIN, angleToDuty(0));
  ledcWrite(FLAP_PIN,  angleToDuty(25));

  Serial.println("READY");
}

void loop() {
  if (binFull) {
    Serial.println("BIN LOCKED - FULL");
    delay(1000);
    return;
  }

  // IR detected → tell Python
  if (digitalRead(IR_PIN) == LOW) {
    Serial.println("IR_TRIGGERED");  // ← Python reads this
    delay(500);
  }

  // Wait for Python to send back 1, 2, or 3
  if (Serial.available()) {
    int x = Serial.parseInt();

    if (x >= 1 && x <= 3) {
      moveServo(x);  // ← moves based on model result

      if (isBinFull()) {
        Serial.println("BIN FULL");
        binFull = true;
      }
    }
  }
}