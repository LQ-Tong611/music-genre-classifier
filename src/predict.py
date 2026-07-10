import argparse
import torch
import librosa
import os
from model import TinyGenreCNN

def analyze_song(audio_path, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']
    
    # 檢查檔案是否存在
    if not os.path.exists(audio_path):
        print(f"❌ 找不到音訊檔案: {audio_path}")
        return
    if not os.path.exists(model_path):
        print(f"❌ 找不到模型權重: {model_path}")
        return

    # 載入模型
    model = TinyGenreCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"\nAnalyzing Audio: {os.path.basename(audio_path)}...\n")

    try:
        # 特徵提取
        y, sr = librosa.load(audio_path, sr=22050, duration=30)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc_tensor = torch.tensor(mfcc).unsqueeze(0).unsqueeze(0).float().to(device)
        
        # 模型預測
        with torch.no_grad():
            outputs = model(mfcc_tensor)
            # 使用 Softmax 計算機率 (若需要觀察原始差距，可調整 Temperature)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
            
        # 整理前三名與其他
        top3_prob, top3_idx = torch.topk(probabilities, 3)
        
        print("Prediction:")
        print("-" * 20)
        
        total_top3 = 0
        for i in range(3):
            genre = GENRES[top3_idx[i].item()].capitalize()
            prob = top3_prob[i].item() * 100
            total_top3 += prob
            print(f"{genre.ljust(10)} {prob:.1f}%")
            
        # 計算剩下的機率
        others_prob = 100.0 - total_top3
        if others_prob < 0: 
            others_prob = 0.0
        print(f"{'Others'.ljust(10)} {others_prob:.1f}%")
        print("\n")

    except Exception as e:
        print(f"❌ 分析失敗: {e}")

if __name__ == "__main__":
    # 設定命令列參數
    parser = argparse.ArgumentParser(description="AI Music Genre Classifier")
    parser.add_argument("song_path", type=str, help="Path to the .wav audio file")
    parser.add_argument("--model", type=str, default="models/genre_cnn.pth", help="Path to the saved model (.pth)")
    
    args = parser.parse_args()
    
    # 執行分析
    analyze_song(args.song_path, args.model)