"""
Dataset Generator
=================
Generates multiple CSV datasets for supervised and unsupervised analysis.
Run this to populate the datasets/ folder.
"""

import os
import numpy as np
import pandas as pd

DATASETS_DIR = os.path.join(os.path.dirname(__file__), "datasets")


def generate_loan_approval():
    """Binary classification: predict loan approval based on applicant data."""
    np.random.seed(42)
    n = 500
    data = {
        "age": np.random.randint(21, 65, n),
        "income": np.random.normal(55000, 20000, n).astype(int),
        "credit_score": np.random.randint(300, 850, n),
        "debt_ratio": np.round(np.random.uniform(0.05, 0.8, n), 2),
        "employment_years": np.random.randint(0, 35, n),
        "loan_amount": np.random.randint(5000, 500000, n),
    }
    score = (
        (np.array(data["credit_score"]) > 650).astype(int)
        + (np.array(data["income"]) > 45000).astype(int)
        + (np.array(data["debt_ratio"]) < 0.4).astype(int)
        + (np.array(data["employment_years"]) > 3).astype(int)
    )
    data["target"] = np.where(score >= 3, "approved", "denied")
    df = pd.DataFrame(data)
    df.to_csv(os.path.join(DATASETS_DIR, "loan_approval.csv"), index=False)
    print(f"  Generated: loan_approval.csv ({n} rows, classification)")


def generate_housing_prices():
    """Regression: predict house price based on features."""
    np.random.seed(123)
    n = 400
    sqft = np.random.randint(600, 5000, n)
    bedrooms = np.random.randint(1, 7, n)
    bathrooms = np.random.randint(1, 5, n)
    age = np.random.randint(0, 80, n)
    garage = np.random.randint(0, 4, n)
    distance_downtown = np.round(np.random.uniform(0.5, 30, n), 1)

    price = (
        sqft * 150
        + bedrooms * 15000
        + bathrooms * 12000
        - age * 800
        + garage * 20000
        - distance_downtown * 3000
        + np.random.normal(0, 20000, n)
    ).astype(int)
    price = np.clip(price, 50000, None)

    df = pd.DataFrame({
        "sqft": sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "house_age": age,
        "garage_spaces": garage,
        "distance_downtown_km": distance_downtown,
        "target": price,
    })
    df.to_csv(os.path.join(DATASETS_DIR, "housing_prices.csv"), index=False)
    print(f"  Generated: housing_prices.csv ({n} rows, regression)")


def generate_iris_like():
    """Multi-class classification: 3 flower species based on measurements."""
    np.random.seed(77)
    n_per_class = 100
    species = []
    data = {"sepal_length": [], "sepal_width": [], "petal_length": [], "petal_width": []}

    centers = [
        (5.0, 3.4, 1.5, 0.2, "setosa"),
        (5.9, 2.8, 4.3, 1.3, "versicolor"),
        (6.6, 3.0, 5.5, 2.0, "virginica"),
    ]
    for sl, sw, pl, pw, name in centers:
        data["sepal_length"].extend(np.random.normal(sl, 0.4, n_per_class))
        data["sepal_width"].extend(np.random.normal(sw, 0.3, n_per_class))
        data["petal_length"].extend(np.random.normal(pl, 0.5, n_per_class))
        data["petal_width"].extend(np.random.normal(pw, 0.2, n_per_class))
        species.extend([name] * n_per_class)

    data["target"] = species
    df = pd.DataFrame(data).round(1)
    df.to_csv(os.path.join(DATASETS_DIR, "flower_species.csv"), index=False)
    print(f"  Generated: flower_species.csv ({n_per_class * 3} rows, multi-class)")


def generate_student_performance():
    """Regression: predict final exam score."""
    np.random.seed(55)
    n = 350
    study_hours = np.round(np.random.uniform(0, 12, n), 1)
    attendance = np.random.randint(40, 100, n)
    prev_gpa = np.round(np.random.uniform(1.0, 4.0, n), 2)
    sleep_hours = np.round(np.random.normal(7, 1.5, n).clip(3, 12), 1)
    extracurricular = np.random.randint(0, 6, n)

    score = (
        study_hours * 5
        + attendance * 0.3
        + prev_gpa * 10
        + sleep_hours * 2
        - extracurricular * 1.5
        + np.random.normal(0, 5, n)
    )
    score = np.clip(score, 0, 100).round(1)

    df = pd.DataFrame({
        "study_hours_per_day": study_hours,
        "attendance_pct": attendance,
        "previous_gpa": prev_gpa,
        "sleep_hours": sleep_hours,
        "extracurricular_activities": extracurricular,
        "target": score,
    })
    df.to_csv(os.path.join(DATASETS_DIR, "student_performance.csv"), index=False)
    print(f"  Generated: student_performance.csv ({n} rows, regression)")


def generate_customer_churn():
    """Binary classification: predict if a customer will churn."""
    np.random.seed(99)
    n = 600
    tenure = np.random.randint(1, 72, n)
    monthly_charges = np.round(np.random.uniform(20, 120, n), 2)
    total_charges = np.round(tenure * monthly_charges * np.random.uniform(0.8, 1.1, n), 2)
    contract_type = np.random.choice(["month-to-month", "one_year", "two_year"], n, p=[0.5, 0.3, 0.2])
    support_tickets = np.random.randint(0, 10, n)
    internet_service = np.random.choice(["fiber", "dsl", "none"], n, p=[0.4, 0.4, 0.2])

    churn_score = (
        (tenure < 12).astype(int) * 2
        + (monthly_charges > 70).astype(int)
        + (np.array(contract_type) == "month-to-month").astype(int) * 2
        + (support_tickets > 4).astype(int)
        + np.random.normal(0, 0.8, n)
    )
    target = np.where(churn_score >= 4, "yes", "no")

    df = pd.DataFrame({
        "tenure_months": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "contract_type": contract_type,
        "support_tickets": support_tickets,
        "internet_service": internet_service,
        "target": target,
    })
    df.to_csv(os.path.join(DATASETS_DIR, "customer_churn.csv"), index=False)
    print(f"  Generated: customer_churn.csv ({n} rows, classification)")


def generate_mall_customers():
    """Clustering dataset: customer segmentation by spending behavior."""
    np.random.seed(33)
    n = 300
    groups = [
        (25, 30, 70, 15, 80),   # young high spenders
        (45, 80, 40, 20, 60),   # middle-age moderate
        (55, 60, 20, 10, 30),   # older low spenders
        (30, 25, 90, 20, 50),   # young very high spenders low income
        (40, 90, 50, 15, 90),   # high income moderate spenders
    ]
    rows = []
    for age_c, income_c, spend_c, inc_std, sp_std in groups:
        gn = n // len(groups)
        ages = np.random.normal(age_c, 8, gn).clip(18, 70).astype(int)
        incomes = np.random.normal(income_c, inc_std, gn).clip(10, 150).astype(int)
        spending = np.random.normal(spend_c, sp_std, gn).clip(1, 100).astype(int)
        visits = np.random.poisson(income_c // 10, gn)
        for i in range(gn):
            rows.append({
                "age": ages[i],
                "annual_income_k": incomes[i],
                "spending_score": spending[i],
                "monthly_visits": visits[i],
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATASETS_DIR, "mall_customers.csv"), index=False)
    print(f"  Generated: mall_customers.csv ({len(df)} rows, clustering)")


def generate_sensor_anomaly():
    """Clustering/anomaly dataset: sensor readings with natural groups."""
    np.random.seed(88)
    n = 250
    temp = np.concatenate([
        np.random.normal(22, 2, 100),   # normal office
        np.random.normal(35, 3, 80),    # server room
        np.random.normal(5, 1.5, 50),   # cold storage
        np.random.normal(60, 5, 20),    # anomaly / overheating
    ])
    humidity = np.concatenate([
        np.random.normal(45, 8, 100),
        np.random.normal(30, 5, 80),
        np.random.normal(80, 10, 50),
        np.random.normal(20, 5, 20),
    ])
    pressure = np.concatenate([
        np.random.normal(1013, 5, 100),
        np.random.normal(1010, 3, 80),
        np.random.normal(1015, 4, 50),
        np.random.normal(1005, 8, 20),
    ])
    vibration = np.concatenate([
        np.random.normal(0.5, 0.2, 100),
        np.random.normal(2.0, 0.5, 80),
        np.random.normal(0.3, 0.1, 50),
        np.random.normal(5.0, 1.0, 20),
    ])

    df = pd.DataFrame({
        "temperature_c": np.round(temp, 1),
        "humidity_pct": np.round(humidity, 1),
        "pressure_hpa": np.round(pressure, 1),
        "vibration_mm_s": np.round(vibration, 2),
    })
    df.to_csv(os.path.join(DATASETS_DIR, "sensor_readings.csv"), index=False)
    print(f"  Generated: sensor_readings.csv ({len(df)} rows, clustering)")


def generate_wine_quality():
    """Multi-class classification: predict wine quality rating."""
    np.random.seed(44)
    n = 450
    alcohol = np.round(np.random.uniform(8, 15, n), 1)
    acidity = np.round(np.random.uniform(3, 9, n), 2)
    sugar = np.round(np.random.uniform(0.5, 15, n), 1)
    sulfur = np.random.randint(10, 200, n)
    density = np.round(np.random.uniform(0.990, 1.005, n), 4)
    ph = np.round(np.random.uniform(2.8, 3.8, n), 2)

    quality_score = (
        (alcohol > 11).astype(int) * 2
        + (acidity < 6).astype(int)
        + (sugar < 5).astype(int)
        + (sulfur < 100).astype(int)
        + np.random.normal(0, 0.5, n)
    )
    quality = np.where(quality_score >= 4, "high",
              np.where(quality_score >= 2, "medium", "low"))

    df = pd.DataFrame({
        "alcohol_pct": alcohol,
        "fixed_acidity": acidity,
        "residual_sugar": sugar,
        "total_sulfur_dioxide": sulfur,
        "density": density,
        "ph": ph,
        "target": quality,
    })
    df.to_csv(os.path.join(DATASETS_DIR, "wine_quality.csv"), index=False)
    print(f"  Generated: wine_quality.csv ({n} rows, multi-class)")


def main():
    os.makedirs(DATASETS_DIR, exist_ok=True)
    print("\n  Generating datasets...")
    print()
    generate_loan_approval()
    generate_housing_prices()
    generate_iris_like()
    generate_student_performance()
    generate_customer_churn()
    generate_mall_customers()
    generate_sensor_anomaly()
    generate_wine_quality()
    print(f"\n  Done! 8 datasets generated in datasets/\n")


if __name__ == "__main__":
    main()
