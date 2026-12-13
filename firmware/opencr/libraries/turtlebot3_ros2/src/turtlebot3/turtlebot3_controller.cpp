/*******************************************************************************
* Copyright 2016 ROBOTIS CO., LTD.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#include "../../include/turtlebot3/turtlebot3_controller.h"

Turtlebot3Controller::Turtlebot3Controller()
{
  const_cmd_vel_ = CONST_VEL;
}

Turtlebot3Controller::~Turtlebot3Controller()
{}

bool Turtlebot3Controller::init(float max_lin_vel, float max_ang_vel, uint8_t scale_lin_vel, uint8_t scale_ang_vel)
{
  // 57600bps baudrate for RC100 control
  rc100_.begin(1);  
  Serial4.begin(57600);  // 진단용: 슬레이브가 UART2 커넥터에 있어도 잡히게

  max_lin_vel_ = max_lin_vel;
  min_lin_vel_ = (-1)*max_lin_vel;
  max_ang_vel_ = max_ang_vel;
  min_ang_vel_ = (-1)*max_ang_vel;
  scale_lin_vel_ = scale_lin_vel;
  scale_ang_vel_ = scale_ang_vel;

  return true;
}

bool Turtlebot3Controller::parseByte(RcParser &p, uint8_t b)
{
  // 순정 RC100::rc100Update와 같은 규칙: FF 55 lo ~lo hi ~hi
  uint8_t inv = ~b;
  if (millis() - p.t > 100) p.state = 0;
  switch (p.state)
  {
    case 0: if (b == 0xFF) { p.state = 1; p.t = millis(); } break;
    case 1: if (b == 0x55) { p.state = 2; p.data = 0; } else p.state = 0; break;
    case 2: p.data = b; p.save = b; p.state = 3; break;
    case 3: p.state = (p.save == inv) ? 4 : 0; break;
    case 4: p.data |= (uint16_t)b << 8; p.save = b; p.state = 5; break;
    case 5: p.state = 0; return (p.save == inv);
    default: p.state = 0; break;
  }
  return false;
}

void Turtlebot3Controller::getRCdata(float *get_cmd_vel)
{
  uint16_t received_data = 0;
  bool got = false;

  static float lin_x = 0.0, ang_z = 0.0;
  static uint32_t last_packet_ms = 0;

  while (Serial2.available())
  {
    uint8_t b = Serial2.read();
    rx_bytes_s2_++;
    if (parseByte(p2_, b)) { received_data = p2_.data; got = true; }
  }
  while (Serial4.available())
  {
    uint8_t b = Serial4.read();
    rx_bytes_s4_++;
    if (parseByte(p4_, b)) { received_data = p4_.data; got = true; }
  }

  // 안전장치: 리모컨 패킷이 300 ms 끊기면 리모컨 속도를 0으로 (연결 끊김 시 폭주 방지)
  if (!got && (millis() - last_packet_ms > 300))
  {
    lin_x = 0.0;
    ang_z = 0.0;
    get_cmd_vel[0] = 0.0;
    get_cmd_vel[1] = 0.0;
  }

  if (got)
  {
    last_packet_ms = millis();
    rx_packets_++;
    rx_last_data_ = received_data;

    if (received_data & RC100_BTN_U)
    {
      lin_x += VELOCITY_LINEAR_X * scale_lin_vel_;
    }
    else if (received_data & RC100_BTN_D)
    {
      lin_x -= VELOCITY_LINEAR_X * scale_lin_vel_;
    }
    else if (received_data & RC100_BTN_L)
    {
      ang_z += VELOCITY_ANGULAR_Z * scale_ang_vel_;
    }
    else if (received_data & RC100_BTN_R)
    {
      ang_z -= VELOCITY_ANGULAR_Z * scale_ang_vel_;
    }
    // 6번은 그리퍼 열기(ROS 쪽 pa18_rc_buttons)로 쓰므로 순정 '0.2 m/s 등속 전진'을 뺐다(12-11)
    else if (received_data & RC100_BTN_5)
    {
      lin_x = 0.0;
      ang_z = 0.0;
    }
    else
    {
      lin_x = lin_x;
      ang_z = ang_z;
    }

    lin_x = constrain(lin_x, min_lin_vel_, max_lin_vel_);
    ang_z = constrain(ang_z, min_ang_vel_, max_ang_vel_);

    get_cmd_vel[0] = lin_x;
    get_cmd_vel[1] = ang_z;
  }
}