# -*- coding: utf-8 -*-

# app.py
from flask import Flask, request, jsonify
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ---------- إعداد التطبيق و تحميل الـ artifacts ----------
app = Flask(__name__)

# حمّل الموديل/الـ vectorizer/الـ encoder
model = joblib.load('employee_model.pkl')
vectorizer = joblib.load('vectorizer (1).pkl')
label_encoder = joblib.load('label_encoder.pkl')

# ---------- إعداد NLTK resources (مرة واحدة) ----------
# لو بتشغّل على سيرفر لأول مرة، تأكد إن الـ stopwords نزلت
nltk.download('stopwords')
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# ---------- دالة preprocessing (نفس اللي استعملتها في التدريب) ----------
def preprocess_text(text: str) -> str:
    """
    نفس خطوات التنظيف اللي استخدمتها أثناء التدريب:
    - ازالة أي حاجة غير حروف
    - تحويل لحروف صغيرة
    - ازالة stopwords
    - stemming
    """
    text = re.sub('[^a-zA-Z]', ' ', text)   # يبقي بس حروف
    tokens = text.lower().split()
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [ps.stem(t) for t in tokens]
    return ' '.join(tokens)

# ---------- دوال بسيطة لاستخراج بيانات من النص (heuristics) ----------
def extract_add_employee_info(raw_text: str):
    """
    استخراج اساسي: name, position, salary
    هذه heuristics بسيطة. لو تريد دقة أعلى نستخدم NER.
    """
    info = {'name': None, 'position': None, 'salary': None}

    # أرقام في النص (غالبًا salary أو id)
    nums = re.findall(r'\d+', raw_text)
    if nums:
        # نعتبر أن آخر رقم غالبًا salary (قابل للتعديل بحسب سياقك)
        info['salary'] = int(nums[-1])

    # اسم الموظف: شوف كلمة بعد 'employee' أو بعد 'named'
    m = re.search(r'employee\s+([A-Za-z]+)', raw_text, re.IGNORECASE)
    if m:
        info['name'] = m.group(1)
        # حاول تاخد الكلمة اللي بعدها كوظيفة (position) لو موجودة
        tokens = raw_text.split()
        try:
            # العثور على موقع الاسم في التوكنز (حسّاس للكلمة المتطابقة)
            idx = next(i for i,t in enumerate(tokens) if t.lower() == info['name'].lower())
            if idx + 1 < len(tokens):
                nxt = tokens[idx+1]
                # لو مش رقم وخليها position كأبسط تخمين
                if not re.match(r'^\d+$', nxt):
                    info['position'] = re.sub('[^A-Za-z]', '', nxt)
        except StopIteration:
            pass
    else:
        m2 = re.search(r'named\s+([A-Za-z]+)', raw_text, re.IGNORECASE)
        if m2:
            info['name'] = m2.group(1)

    return info

def extract_search_id(raw_text: str):
    """
    استخراج id من جملة البحث (مثلاً 'find employee 3' -> 3)
    """
    m = re.search(r'\b(?:id\s*|number\s*|no\.?\s*|)\s*(\d+)\b', raw_text, re.IGNORECASE)
    if m:
        return int(m.group(1))
    # لو مفيش pattern فوق، خد آخر رقم
    nums = re.findall(r'\d+', raw_text)
    if nums:
        return int(nums[-1])
    return None

# ---------- endpoint رئيسي للتوقع ----------
@app.route('/predict', methods=['POST'])
def predict():
    """
    متوقع JSON:
    {
      "text": "please add employee Ahmed developer 5000"
    }

    الرد سيكون:
    {
      "intent": "add_employee",
      "intent_confidence": 0.95,    # (اختياري لو عند الموديل predict_proba)
      "entities": {...}             # بيانات مستخرجة heuristics
    }
    """
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'send JSON with "text" field'}), 400

    raw_text = data['text']
    # preprocessing مثل التدريب
    cleaned = preprocess_text(raw_text)

    # تحويل للنموذج
    X = vectorizer.transform([cleaned])   # ملاحظة: لا تستخدم .toarray() لو حجم الـ vocab كبير
    pred_num = model.predict(X)           # مصفوفة [label_num]
    intent = label_encoder.inverse_transform(pred_num)[0]

    # optional: confidence (لو الموديل يدعم predict_proba)
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        confidence = float(proba.max())

    # استخراج entities بسيط
    entities = {}
    if intent == 'add_employee':
        entities = extract_add_employee_info(raw_text)
    elif intent == 'search_employee':
        entities = {'id': extract_search_id(raw_text)}
    else:
        entities = {}

    response = {
        'intent': intent,
        'confidence': confidence,
        'entities': entities
    }

    return jsonify(response), 200

# صحت الخدمة
@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'}), 200

if __name__ == '__main__':
    # لتشغيل محلي: python app.py
    app.run(host='0.0.0.0', port=5000, debug=True)
