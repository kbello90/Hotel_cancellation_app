import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load trained model
model = joblib.load('decision_tree_booking_cancellation.pkl')

# Streamlit app configuration
st.set_page_config(page_title="Booking Cancellation Predictor", layout="wide")
st.title("🏨 Hotel Booking Cancellation Predictor by Karen Bello")
st.markdown("Upload your own booking data or use the example file to predict if a reservation is likely to be cancelled.")

# Select data source
data_source = st.radio("Choose data source:", ["Upload your own file", "Use example Hotel Prediction file"])

# File uploader if user chooses to upload
uploaded_file = None
if data_source == "Upload your own file":
    uploaded_file = st.file_uploader("📤 Upload CSV file with booking data", type=["csv"])
else:
    uploaded_file = "Hotel Prediction.csv"  # Your preloaded sample file

# Sample features used by the model
feature_names = [
    'no_of_adults', 'no_of_children', 'no_of_weekend_nights', 'no_of_week_nights',
    'required_car_parking_space', 'lead_time', 'arrival_year', 'arrival_month', 'arrival_date',
    'repeated_guest', 'no_of_previous_cancellations', 'no_of_previous_bookings_not_canceled',
    'avg_price_per_room', 'no_of_special_requests',
    'type_of_meal_plan_Meal Plan 2', 'type_of_meal_plan_Meal Plan 3', 'type_of_meal_plan_Not Selected',
    'room_type_reserved_Room_Type 2', 'room_type_reserved_Room_Type 3', 'room_type_reserved_Room_Type 4',
    'room_type_reserved_Room_Type 5', 'room_type_reserved_Room_Type 6', 'room_type_reserved_Room_Type 7',
    'market_segment_type_Complementary', 'market_segment_type_Corporate',
    'market_segment_type_Offline', 'market_segment_type_Online'
]

# Main logic
if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # Fill in missing dummy columns with 0
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0

    # Reorder columns to match model's input
    df = df[feature_names]

    # Make predictions
    x = df
    preds = model.predict(x)
    df['Cancellation_Prediction'] = preds
    df['Cancellation_Prediction'] = df['Cancellation_Prediction'].map({1: 'Cancelled', 0: 'Not Cancelled'})

    # Show results
    st.success("✅ Predictions completed!")
    st.write(f"📦 Total bookings processed: {len(df)}")
    st.dataframe(df[['Cancellation_Prediction'] + feature_names].head(10))

    # Show cancellation summary
    st.write("### 🔍 Cancellation Summary")
    st.write(df['Cancellation_Prediction'].value_counts())
    

    # Download predictions
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("📥 Download Predictions CSV", data=csv, file_name="booking_predictions.csv", mime="text/csv")

else:
    st.info("Please upload a CSV file or use the example Hotel Prediction data.")


