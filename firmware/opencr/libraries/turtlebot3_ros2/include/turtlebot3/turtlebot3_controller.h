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

#ifndef TURTLEBOT3_CONTROLLER_H_
#define TURTLEBOT3_CONTROLLER_H_

#include <RC100.h>

#define CONST_VEL 0.2

#define VELOCITY_LINEAR_X                0.01   // m/s
#define VELOCITY_ANGULAR_Z               0.1    // rad/s

class Turtlebot3Controller
{
 public:
  Turtlebot3Controller();
  ~Turtlebot3Controller();

  bool init(float max_lin_vel, float max_ang_vel, uint8_t scale_lin_vel = 1, uint8_t scale_ang_vel = 1);

  void getRCdata(float *get_cmd_vel);

  // 수신 진단 카운터 (제어 테이블 112~119)
  uint16_t rx_bytes_s2_ = 0;   // Serial2(UART1 커넥터) 받은 바이트 수
  uint16_t rx_bytes_s4_ = 0;   // Serial4(UART2 커넥터) 받은 바이트 수
  uint16_t rx_packets_  = 0;   // 체크섬 통과한 RC-100 패킷 수
  uint16_t rx_last_data_ = 0;  // 마지막 버튼 값

 private:
  struct RcParser { uint8_t state = 0; uint8_t save = 0; uint16_t data = 0; uint32_t t = 0; };
  bool parseByte(RcParser &p, uint8_t b);
  RcParser p2_, p4_;

  RC100 rc100_;

  double const_cmd_vel_;

  float max_lin_vel_;
  float min_lin_vel_;
  float max_ang_vel_;
  float min_ang_vel_;
  uint8_t scale_lin_vel_;
  uint8_t scale_ang_vel_;
};

#endif // TURTLEBOT3_CONTROLLER_H_
