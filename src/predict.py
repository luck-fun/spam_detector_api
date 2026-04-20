import pandas as pd
from catboost import CatBoostClassifier

_model = None

def load_model():
    global _model
    if _model is None:
        _model = CatBoostClassifier()
        _model.load_model('spam_detector1.cbm')
        
    return _model


def predict(text: str):
    model = load_model()
    
    df = pd.DataFrame({'text': [text]})

    proba = model.predict_proba(df)[0][1]
    is_spam = proba > 0.5
    
    return is_spam, float(proba)


if __name__ == '__main__':
    test = 'Free prizes'
    is_spam, proba = predict(test)
    print(f"Спам: {is_spam}, Вероятность: {proba:.3f}")