import torch
import sys
import os

# 确保能找到 human_plan 模块
sys.path.append(os.path.abspath("."))

from human_plan.utils.nn_retarget_formano import HandActuationNet

def main():
    print("1. 正在初始化重定向网络 (HandActuationNet)...")
    # 输入30维 (左右手各15个3D关键点)，输出24维 (左右手各12个自由度的电机指令)
    model = HandActuationNet(input_dim=30, output_dim=24)
    
    print("2. 正在加载预训练权重 (hand_actuation_net.pth)...")
    # 加载作者开源的预训练权重
    weight_path = "hand_actuation_net.pth"
    model.load_state_dict(torch.load(weight_path, map_location="cpu"))
    model.eval()  # 设置为推理模式
    print("✅ 权重加载成功！\n")

    print("3. 模拟一次实时推理调用 (Inference)...")
    # 假设我们通过 MANO 模型解算出了左右手各 15 个 3D 关键点的位置
    # 这里我们用随机生成的 Tensor 模拟一次实时的手部动作 (Batch Size = 1)
    dummy_left_hand_keypoints = torch.randn(1, 15)
    dummy_right_hand_keypoints = torch.randn(1, 15)
    
    # 按照网络要求的格式拼接 (Concat)
    dummy_input = torch.cat([dummy_left_hand_keypoints, dummy_right_hand_keypoints], dim=-1)
    
    # 记录前向传播时间
    import time
    start_time = time.time()
    
    # 执行无梯度的前向传播推理
    with torch.no_grad():
        predicted_robot_actions = model(dummy_input)
        
    latency = (time.time() - start_time) * 1000  # 转换为毫秒
    
    print("✅ 推理完成！")
    print(f"⏱️ 推理耗时: {latency:.2f} ms")
    print("-" * 50)
    print("👉 伪造的人类左手关键点输入维度:", dummy_left_hand_keypoints.shape)
    print("👉 伪造的人类右手关键点输入维度:", dummy_right_hand_keypoints.shape)
    print("🤖 预测输出的机器人电机指令维度:", predicted_robot_actions.shape)
    print("\n输出的前几个电机角度值示例:\n", predicted_robot_actions[0, :5].numpy())
    print("-" * 50)
    print("这个输出结果 (24维向量) 就可以直接作为 PD 控制器的 Target 发送给 Isaac Lab 中的 Inspire 灵巧手了！")

if __name__ == "__main__":
    main()
