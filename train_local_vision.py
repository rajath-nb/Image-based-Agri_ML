import os
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv('api.env')

DATABASE_URL = os.getenv("DATABASE_URL")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

engine = create_engine(DATABASE_URL)

def export_and_train():
    print("📥 Exporting verified image logs from Supabase...")
    df = pd.read_sql_query("SELECT * FROM plant_image_logs WHERE is_verified = TRUE", engine)
    
    print(f"Collected {len(df)} verified training samples.")
    
    # Save training dataset locally for model fine-tuning
    df.to_csv("verified_crop_deformities_dataset.csv", index=False)
    print("✅ Training dataset saved as 'verified_crop_deformities_dataset.csv'.")

if __name__ == "__main__":
    export_and_train()