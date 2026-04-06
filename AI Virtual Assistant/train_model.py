import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

def generate_synthetic_data(num_samples=1000):
    print(f"Generating {num_samples} synthetic profiles...")
    np.random.seed(42)
    
    # Generate 'Real' Profiles (Class 0)
    num_real = int(num_samples * 0.5)
    real_followers = np.random.randint(100, 10000, num_real)
    real_following = np.random.randint(50, 1000, num_real)
    real_age = np.random.randint(180, 3650, num_real) # 6 months to 10 years
    real_posts = np.random.randint(50, 2000, num_real)
    real_pic = np.random.choice([1, 0], num_real, p=[0.95, 0.05])
    real_bio_len = np.random.randint(20, 150, num_real)
    
    real_data = pd.DataFrame({
        'follower_count': real_followers,
        'following_count': real_following,
        'account_age_days': real_age,
        'num_posts': real_posts,
        'has_profile_pic': real_pic,
        'bio_length': real_bio_len,
        'is_fake': 0
    })
    
    # Generate 'Fake' Profiles (Class 1)
    num_fake = num_samples - num_real
    fake_followers = np.random.randint(0, 100, num_fake)
    fake_following = np.random.randint(500, 5000, num_fake)
    fake_age = np.random.randint(1, 180, num_fake) # under 6 months
    fake_posts = np.random.randint(0, 20, num_fake)
    fake_pic = np.random.choice([0, 1], num_fake, p=[0.8, 0.2])
    fake_bio_len = np.random.randint(0, 30, num_fake)
    
    fake_data = pd.DataFrame({
        'follower_count': fake_followers,
        'following_count': fake_following,
        'account_age_days': fake_age,
        'num_posts': fake_posts,
        'has_profile_pic': fake_pic,
        'bio_length': fake_bio_len,
        'is_fake': 1
    })
    
    df = pd.concat([real_data, fake_data], ignore_index=True)
    
    # Add some noise to make it realistic
    df = df.sample(frac=1).reset_index(drop=True)
    
    # Ensure data dir exists
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/synthetic_profiles.csv', index=False)
    print("Saved synthetic dataset to data/synthetic_profiles.csv")
    return df

def train_model():
    print("Loading datasets...")
    df = generate_synthetic_data(2000)
    
    X = df.drop('is_fake', axis=1)
    y = df['is_fake']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Training RandomForest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\nModel Accuracy: {acc * 100:.2f}%")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    print("Saving model and scaler...")
    joblib.dump(model, 'model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    print("Saved model.pkl and scaler.pkl successfully!")

if __name__ == "__main__":
    train_model()
