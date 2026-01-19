# test_sentiment_real.py
import sys
import os
import time

# Thêm đường dẫn project để import được modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agents.sentiment_agent import SentimentAnalysisAgent

def main():
    print("🚀 Đang khởi tạo Sentiment Agent (PhoBERT)...")
    try:
        # Agent sẽ tự tải model 'winvoker/phobert-base-sentiment' về cache
        agent = SentimentAnalysisAgent()
        print("✅ Model loaded successfully on device:", agent.device)
    except Exception as e:
        print(f"❌ Lỗi load model: {e}")
        return

    # Dữ liệu test thực tế (Mô phỏng các câu trong bài báo luật)
    test_sentences = [
        "Dự thảo Luật Công nghiệp công nghệ số tạo hành lang pháp lý minh bạch, thúc đẩy đổi mới sáng tạo.", # Mong đợi: Positive
        "Nhiều quy định về giấy phép con gây khó khăn, cản trở sự phát triển của doanh nghiệp startup.",    # Mong đợi: Negative
        "Bộ Thông tin và Truyền thông tổ chức hội thảo lấy ý kiến đóng góp cho dự thảo luật vào ngày mai."   # Mong đợi: Neutral
    ]

    print("\n📊 Bắt đầu phân tích batch...")
    start_time = time.time()
    
    # Chạy phân tích
    results = agent.batch_analyze(test_sentences)
    
    end_time = time.time()
    duration = end_time - start_time

    # In kết quả
    print(f"\n⏱️ Thời gian xử lý: {duration:.4f} giây ({duration/len(test_sentences):.4f}s / câu)")
    print("-" * 60)
    
    for text, res in zip(test_sentences, results):
        print(f"📝 Text: {text[:60]}...")
        print(f"   🏷️ Label: {res['sentiment_label']}")
        print(f"   📉 Score: {res['confidence_score']:.4f}")
        print("-" * 60)

if __name__ == "__main__":
    main()