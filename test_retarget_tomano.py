import torch
import sys
import os

# 确保能找到 human_plan 模块
sys.path.append(os.path.abspath("."))

from human_plan.utils.nn_retarget_tomano import HandActuationNet

def main():
    print("1. 正在初始化逆向重定向网络 (HandActuationNet for Robot->MANO)...")
    # 输入24维 (左右手机器人电机指令)，输出30维 (左右手各15个PCA手部特征参数)
    model = HandActuationNet(input_dim=24, output_dim=30)
    
    print("2. 正在加载预训练权重 (hand_mano_retarget_net.pth)...")
    weight_path = "hand_mano_retarget_net.pth"
    model.load_state_dict(torch.load(weight_path, map_location="cpu"))
    model.eval()  # 设置为推理模式
    print("✅ 权重加载成功！\n")

    print("3. 模拟一次数据预处理调用 (Data Prep)...")
    # 假设你在仿真器里用手柄遥控机器人抓起了一个苹果，记录下了那一瞬间的 24 个电机角度
    dummy_robot_qpos = torch.randn(1, 24)
    
    import time
    start_time = time.time()
    
    with torch.no_grad():
        predicted_mano_params = model(dummy_robot_qpos)
        
    latency = (time.time() - start_time) * 1000
    
    print("✅ 逆向推演完成！")
    print(f"⏱️ 推理耗时: {latency:.2f} ms")
    print("-" * 50)
    print("🤖 伪造的机器人电机指令输入维度:", dummy_robot_qpos.shape)
    print("👉 预测输出的人类 MANO 参数维度:", predicted_mano_params.shape)
    print("\n输出的前几个 MANO 参数值示例:\n", predicted_mano_params[0, :5].numpy())
    print("-" * 50)
    print("有了这个 30 维的输出，你就可以把你的机器遥操作数据，伪装成人类视频数据喂给大模型训练了！")

if __name__ == "__main__":
    main()
