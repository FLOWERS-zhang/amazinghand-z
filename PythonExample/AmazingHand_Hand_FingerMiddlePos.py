import time
import numpy as np

from rustypot import Scs0009PyController


ID_1 = 5 #Change to servo ID you want to calibrate 
ID_2 = 6 #Change to servo ID you want to calibrate 
MiddlePos_1 = 0 #Middle position for servo ID_1 
MiddlePos_2 = 0 #Middle position for servo ID_2


c = Scs0009PyController(
        serial_port="/dev/ttyACM0",
        baudrate=1000000,
        timeout=0.5,
    )

# try:
#     c = Scs0009PyController("/dev/ttyACM0", 1000000, 0.5)
#     print("连接成功！串口已打开")
    
#     # 测试 ping 两个舵机
#     print("ID 1 是否在线:", c.ping(1))
#     print("ID 2 是否在线:", c.ping(2))
    
#     # 如果 ping 返回 True，就说明通信正常了
# except Exception as e:
#     print("连接失败：", e)

def main():
    

    c.write_torque_enable(ID_1, 1)  #给舵机上电，使舵机可以工作
    c.write_torque_enable(ID_2, 1) 
    #1 = On / 2 = Off / 3 = Free
    # value = 1：开启力矩（On），舵机上电并能输出力矩，会努力保持/到达目标位置。
    # value = 2：关闭力矩（Off），一般停止输出力矩但仍受机械阻尼（具体行为取决固件）。
    # value = 3：Free（自由），把舵机放空（无力矩、可手动移动）。

    while True:
    
        ServosInMiddle()
        time.sleep(3)




def ServosInMiddle ():
    
    c.write_goal_speed(ID_1, 6) # Set speed for ID_1 to 6 => Max Speed
    c.write_goal_speed(ID_2, 6) # Set speed for ID_1 to 6 => Max Speed
    Pos_1 = np.deg2rad(MiddlePos_1)
    Pos_2 = np.deg2rad(MiddlePos_2)
    c.write_goal_position(ID_1, Pos_1)
    c.write_goal_position(ID_2, Pos_2)
    time.sleep(0.01)



if __name__ == '__main__':
    main()


