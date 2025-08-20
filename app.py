import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from flask import Flask, request, jsonify # 導入 Flask 相關模組

# 初始化 Flask 應用
app = Flask(__name__)

class ML_BaccaratModel:
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.history = []
        self.model = XGBClassifier(n_estimators=100, random_state=42)
        self.le = LabelEncoder()
        self.is_trained = False
        # 擬合 LabelEncoder，確保包含所有可能的標籤
        self.le.fit(["庄", "闲", "和"])

    def _create_features(self, data):
        """將歷史數據轉為特徵向量"""
        X, y = [], []
        for i in range(len(data) - self.window_size):
            # 取窗口內的數據作為特徵
            features = data[i:i+self.window_size]
            # 下一個結果作為標籤
            label = data[i+self.window_size]
            X.append(features)
            y.append(label)
        return np.array(X), np.array(y)

    def fit(self, new_history):
        # 轉換文字為數字
        numeric_history = self.le.transform(new_history).tolist()
        self.history.extend(numeric_history)
        
        # 當歷史數據足夠時才訓練模型
        if len(self.history) >= self.window_size * 2: # 使用 >= 確保足夠的訓練數據
            X, y = self._create_features(self.history)
            if len(X) > 0: # 確保有特徵和標籤可以訓練
                self.model.fit(X, y)
                self.is_trained = True

    def predict(self):
        # 如果模型未訓練或歷史數據不足，則使用簡單統計
        if not self.is_trained or len(self.history) < self.window_size:
            # fallback to simple statistics
            counts = np.bincount(self.history)
            prediction_num = np.argmax(counts) if counts.sum() > 0 else 0
            confidence = counts[prediction_num] / len(self.history) if len(self.history) > 0 else 0.5
            return self.le.inverse_transform([prediction_num])[0], float(confidence)
        
        # 取最近 window_size 個數據作為特徵進行預測
        recent_features = np.array(self.history[-self.window_size:]).reshape(1, -1)
        prediction_num = self.model.predict(recent_features)[0]
        # 取得預測概率
        proba = self.model.predict_proba(recent_features)[0]
        confidence = float(proba[prediction_num])
        
        return self.le.inverse_transform([prediction_num])[0], confidence

# 創建模型實例
model = ML_BaccaratModel()

# 定義一個簡單的根路由，用於測試應用是否正常運行
@app.route('/')
def home():
    return "百家樂預測模型服務已啟動！"

# 定義預測路由
@app.route('/predict', methods=['POST'])
def predict_baccarat():
    data = request.json
    if not data or 'history' not in data:
        return jsonify({"error": "請提供 'history' 列表"}), 400
    
    game_history = data['history']
    
    try:
        # 更新模型歷史並訓練
        model.fit(game_history)
        
        # 進行預測
        prediction, confidence = model.predict()
        
        return jsonify({
            "prediction": prediction,
            "confidence": confidence,
            "is_trained": model.is_trained
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# 主程式入口
if __name__ == '__main__':
    # 在本地運行時使用，部署時由 Gunicorn 處理
    app.run(host='0.0.0.0', port=5000)
