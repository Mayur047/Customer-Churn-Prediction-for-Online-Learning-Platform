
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
