import time

print("Session keep-alive started...")
while True:
    time.sleep(300)  # 每 300 秒 (5分钟) 醒来一次
    print("I am still alive...")