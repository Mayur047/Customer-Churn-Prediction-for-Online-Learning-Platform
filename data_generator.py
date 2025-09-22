import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_online_learning_churn_data(n_samples=10000):
    """
    Generate synthetic dataset for online learning platform churn prediction
    """
    np.random.seed(42)
    random.seed(42)
    
    print(f"Generating {n_samples} synthetic customer records...")
    
    # Demographics
    ages = np.random.normal(35, 12, n_samples).astype(int)
    ages = np.clip(ages, 18, 70)  # Clip to reasonable age range
    
    genders = np.random.choice(['Male', 'Female', 'Other'], n_samples, p=[0.45, 0.50, 0.05])
    
    locations = np.random.choice(['Urban', 'Suburban', 'Rural'], n_samples, p=[0.60, 0.30, 0.10])
    
    education_levels = np.random.choice([
        'High School', 'Bachelor', 'Master', 'PhD', 'Other'
    ], n_samples, p=[0.20, 0.40, 0.25, 0.10, 0.05])
    
    # Subscription and engagement metrics
    subscription_length = np.random.exponential(8, n_samples)  # months
    subscription_length = np.clip(subscription_length, 1, 60)
    
    # Payment methods
    payment_methods = np.random.choice([
        'Credit Card', 'PayPal', 'Bank Transfer', 'Mobile Payment'
    ], n_samples, p=[0.50, 0.25, 0.15, 0.10])
    
    # Course and learning metrics
    courses_enrolled = np.random.poisson(3, n_samples) + 1  # At least 1 course
    courses_completed = np.minimum(courses_enrolled, 
                                 np.random.binomial(courses_enrolled, 0.6))
    
    course_completion_rate = courses_completed / courses_enrolled
    
    # Time-based metrics
    total_time_spent = np.random.gamma(2, 50, n_samples)  # hours
    avg_session_duration = np.random.gamma(1.5, 20, n_samples)  # minutes
    
    days_since_last_login = np.random.exponential(5, n_samples)
    days_since_last_login = np.clip(days_since_last_login, 0, 90)
    
    # Engagement metrics
    forum_posts = np.random.poisson(2, n_samples)
    video_completion_rate = np.random.beta(3, 2, n_samples)  # Skewed towards higher completion
    quiz_scores = np.random.normal(75, 15, n_samples)
    quiz_scores = np.clip(quiz_scores, 0, 100)
    
    # Support and technical metrics
    support_tickets = np.random.poisson(1, n_samples)
    mobile_app_usage = np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
    
    # Device and platform metrics
    devices_used = np.random.choice(['Mobile Only', 'Desktop Only', 'Both'], 
                                  n_samples, p=[0.30, 0.25, 0.45])
    
    # Create feature correlations for more realistic data
    # Users with higher engagement tend to have lower churn
    engagement_score = (
        0.3 * course_completion_rate + 
        0.2 * (video_completion_rate) + 
        0.2 * (quiz_scores / 100) + 
        0.15 * (1 - days_since_last_login / 90) +
        0.15 * (total_time_spent / np.max(total_time_spent))
    )
    
    # Subscription satisfaction
    subscription_satisfaction = (
        0.4 * engagement_score +
        0.2 * (subscription_length / np.max(subscription_length)) +
        0.2 * (1 - support_tickets / np.max(support_tickets)) +
        0.2 * np.random.normal(0.5, 0.2, n_samples)
    )
    subscription_satisfaction = np.clip(subscription_satisfaction, 0, 1)
    
    # Generate churn based on multiple factors
    churn_probability = (
        0.4 * (1 - engagement_score) +
        0.3 * (1 - subscription_satisfaction) +
        0.1 * (days_since_last_login / 90) +
        0.1 * (support_tickets / np.max(support_tickets)) +
        0.1 * np.random.random(n_samples)
    )
    
    # Add some noise and ensure realistic churn rate (around 20-30%)
    churn_probability = np.clip(churn_probability, 0, 1)
    churn_threshold = np.percentile(churn_probability, 75)  # Top 25% likely to churn
    churn = (churn_probability > churn_threshold).astype(int)
    
    # Create DataFrame
    data = {
        'customer_id': range(1, n_samples + 1),
        'age': ages,
        'gender': genders,
        'location': locations,
        'education_level': education_levels,
        'subscription_length': subscription_length.round(1),
        'payment_method': payment_methods,
        'courses_enrolled': courses_enrolled,
        'courses_completed': courses_completed,
        'course_completion_rate': course_completion_rate.round(3),
        'total_time_spent': total_time_spent.round(1),
        'avg_session_duration': avg_session_duration.round(1),
        'days_since_last_login': days_since_last_login.round(1),
        'forum_posts': forum_posts,
        'video_completion_rate': video_completion_rate.round(3),
        'quiz_scores': quiz_scores.round(1),
        'support_tickets': support_tickets,
        'mobile_app_usage': mobile_app_usage,
        'devices_used': devices_used,
        'engagement_score': engagement_score.round(3),
        'subscription_satisfaction': subscription_satisfaction.round(3),
        'churn': churn
    }
    
    df = pd.DataFrame(data)
    
    # Add some missing values to make it more realistic
    missing_rate = 0.02  # 2% missing values
    for col in ['quiz_scores', 'avg_session_duration', 'forum_posts']:
        missing_mask = np.random.random(n_samples) < missing_rate
        df.loc[missing_mask, col] = np.nan
    
    print(f"Dataset generated successfully!")
    print(f"Shape: {df.shape}")
    print(f"Churn rate: {df['churn'].mean()*100:.1f}%")
    print(f"Missing values: {df.isnull().sum().sum()}")
    
    return df

def create_data_description():
    """Create a data description file"""
    description = """
# Online Learning Platform Churn Dataset

## Dataset Description
This synthetic dataset contains customer information for an online learning platform, designed for churn prediction analysis.

## Features Description:

### Demographics
- **customer_id**: Unique identifier for each customer
- **age**: Customer age (18-70 years)
- **gender**: Customer gender (Male, Female, Other)
- **location**: Geographic location type (Urban, Suburban, Rural)
- **education_level**: Educational background (High School, Bachelor, Master, PhD, Other)

### Subscription Information
- **subscription_length**: Length of subscription in months
- **payment_method**: Payment method used (Credit Card, PayPal, Bank Transfer, Mobile Payment)

### Learning Engagement
- **courses_enrolled**: Number of courses enrolled in
- **courses_completed**: Number of courses completed
- **course_completion_rate**: Ratio of completed to enrolled courses (0-1)
- **total_time_spent**: Total time spent learning (hours)
- **avg_session_duration**: Average session duration (minutes)

### Activity Metrics
- **days_since_last_login**: Days since last platform access
- **forum_posts**: Number of forum posts made
- **video_completion_rate**: Average video completion rate (0-1)
- **quiz_scores**: Average quiz scores (0-100)

### Support and Technical
- **support_tickets**: Number of support tickets raised
- **mobile_app_usage**: Whether customer uses mobile app (0/1)
- **devices_used**: Device usage pattern (Mobile Only, Desktop Only, Both)

### Derived Features
- **engagement_score**: Composite engagement score (0-1)
- **subscription_satisfaction**: Estimated satisfaction score (0-1)

### Target Variable
- **churn**: Whether customer churned (0 = Retained, 1 = Churned)

## Dataset Statistics
- Total samples: 10,000
- Features: 21
- Target variable: Binary classification (churn/no churn)
- Missing values: ~2% in quiz_scores, avg_session_duration, forum_posts
- Churn rate: ~25%

## Use Cases
1. Predicting customer churn using machine learning models
2. Identifying key factors influencing customer retention
3. Developing personalized retention strategies
4. A/B testing for platform improvements
"""
    
    with open('dataset_description.md', 'w') as f:
        f.write(description)
    
    print("Dataset description saved to 'dataset_description.md'")

if __name__ == "__main__":
    # Generate the dataset
    df = generate_online_learning_churn_data(10000)
    
    # Save to CSV
    df.to_csv(r"C:\Users\ankit\OneDrive\Desktop\churn-prediction\data\online_learning_churn_data.csv", index=False)
    print("Dataset saved to 'C:\\Users\\ankit\\OneDrive\\Desktop\\churn-prediction\\data\\online_learning_churn_data.csv'")
    # Create data description
    create_data_description()
    
    # Display basic info
    print("\n" + "="*50)
    print("DATASET PREVIEW")
    print("="*50)
    print(df.head())
    print("\n" + "="*50)
    print("DATASET INFO")
    print("="*50)
    print(df.info())
    print("\n" + "="*50)
    print("CHURN DISTRIBUTION")
    print("="*50)
    print(df['churn'].value_counts(normalize=True))