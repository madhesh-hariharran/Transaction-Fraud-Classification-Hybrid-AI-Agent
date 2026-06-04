"""
generate_mock_data.py
~~~~~~~~~~~~~~~~~~~~~
Generates transactions.csv for the Fraud Detection AI Agent.

Each record includes avg_transaction_amount — a hardcoded per-account
baseline representing the account holder's historical average spend.
RULE_010 in the rule engine compares amount > 3 * avg_transaction_amount
directly at evaluation time; no pre-computed boolean is needed.

Hardcoding the average is deliberate: with only 50 rows a meaningful
per-account average cannot be computed from the dataset itself. Real
systems derive this from months of per-account transaction history.

Usage:
    python generate_mock_data.py
"""

import random
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


RANDOM_SEED = 42

MERCHANT_CATEGORIES_NORMAL = [
    "Grocery", "Retail", "Restaurant", "Pharmacy", "Utilities",
    "Healthcare", "Subscription", "Travel", "Education", "Fuel",
]

MERCHANT_CATEGORIES_HIGH_RISK = [
    "Gambling", "Crypto Exchange", "Wire Transfer", "Adult Content",
    "Pawn Shop", "Money Service",
]

COUNTRIES_FOREIGN = [
    "Nigeria", "Romania", "Russia", "Ukraine",
    "North Korea", "Anonymous VPN", "Cayman Islands",
]

ACCOUNT_HOLDERS = [
    "Akash Subramaniam", "Priya Kannan", "Rahul Manikandan", "Divya Iyer",
    "Kiran Reddy", "Sneha Shree", "Arya Krishnan", "Pooja Krishnan",
    "Suresh Babu", "Ananya Chokkalingham", "Vikram Ramankrishnan", "Meera Rajashekar",
    "Rehman Khan", "Kavya Menon", "Siddharth Abhimanyu",
]

BANKS = ["HDFC Bank", "SBI", "ICICI Bank", "Axis Bank", "Kotak Mahindra"]
TRANSACTION_TYPES = ["Debit", "Credit", "Transfer", "Purchase"]

MERCHANT_CATALOGUE = {
    "Grocery": ["BigBasket Stores", "More Supermarket", "DMart Retail"],
    "Retail": ["Myntra Fashion", "Reliance Trends", "Croma Electronics"],
    "Restaurant": ["Zomato Orders", "Swiggy Eats", "Café Coffee Day"],
    "Pharmacy": ["Apollo Pharmacy", "MedPlus Health", "Netmeds Online"],
    "Utilities": ["BESCOM Electric", "Chennai Metro Water", "Tata Power"],
    "Healthcare": ["Apollo Hospitals", "Fortis Care", "Max Health"],
    "Subscription": ["Netflix India", "Spotify Premium", "Amazon Prime"],
    "Travel": ["MakeMyTrip", "IndiGo Airlines", "IRCTC Booking"],
    "Education": ["Byju's Learning", "Coursera India", "Unacademy"],
    "Fuel": ["Indian Oil Bunks", "BPCL Petrol", "HP Gas Station"],
    "Gambling": ["BetWin Casino", "Online Slots 24", "Lucky Draw Hub"],
    "Crypto Exchange": ["CoinSwap Pro", "BitVault Exchange", "CryptoTrade IN"],
    "Wire Transfer": ["Int'l Wire Co.", "FastTransfer Global", "RemitPro"],
    "Adult Content": ["AdultStream VIP", "PrivateMedia Hub"],
    "Pawn Shop": ["QuickCash Pawn", "GoldLoan Express"],
    "Money Service": ["MoneyGram Agent", "Western Union Out"],
}

AMOUNT_RANGE_LEGITIMATE = (500.00, 15_000.00)
AMOUNT_RANGE_SUSPICIOUS = (20_000.00, 60_000.00)
AMOUNT_RANGE_FRAUD = (75_000.00, 5_00_000.00)

# Hardcoded per-label avg_transaction_amount ranges (INR).
# Legitimate : normal retail averages — amounts rarely exceed 3x
# Suspicious : elevated baseline — some will exceed 3x, some won't
# Likely Fraud: low baseline — the high fraud amount is always a large multiple
AVG_AMOUNT_BY_LABEL = {
    "Legitimate": (3_000.00, 12_000.00),
    "Suspicious": (8_000.00, 25_000.00),
    "Likely Fraud": (1_000.00, 8_000.00),
}


def _make_timestamp(base_date: datetime, hour: int) -> datetime:
    """Build a transaction timestamp for a given date and explicit hour.

    Args:
        base_date: The date component to use.
        hour: The exact hour (0-23).

    Returns:
        A datetime with randomised minutes and seconds.
    """
    return datetime(
        base_date.year, base_date.month, base_date.day,
        hour, random.randint(0, 59), random.randint(0, 59),
    )


def _random_merchant_name(category: str) -> str:
    """Return a synthetic merchant name for a given category.

    Args:
        category: Merchant category string.

    Returns:
        A merchant name string.
    """
    return random.choice(MERCHANT_CATALOGUE.get(category, ["Unknown Merchant"]))


def _random_ip(is_foreign: bool) -> str:
    """Generate a synthetic IP address.

    Args:
        is_foreign: If True, generates a foreign-range IP.

    Returns:
        Dotted-decimal IP address string.
    """
    if is_foreign:
        return (
            f"{random.randint(41, 102)}."
            f"{random.randint(0, 255)}."
            f"{random.randint(0, 255)}."
            f"{random.randint(1, 254)}"
        )
    return f"192.168.{random.randint(1, 10)}.{random.randint(1, 254)}"


def _make_transaction(
    *,
    amount: float,
    avg_transaction_amount: float,
    is_foreign: bool,
    rapid_succession: bool,
    merchant_category: str,
    new_device: bool,
    account_age_days: int,
    failed_auth_attempts: int,
    previous_fraud_flag: bool,
    label: str,
    timestamp: datetime,
) -> dict:
    """Construct a single transaction record dictionary.

    avg_transaction_amount is stored as a plain numeric field. RULE_010
    in the rule engine evaluates amount > 3 * avg_transaction_amount
    directly using the exceeds_multiple_of operator. No pre-computed
    boolean is stored in the dataset.

    Args:
        amount: Transaction value in INR.
        avg_transaction_amount: Account holder's historical average
            transaction amount in INR.
        is_foreign: True if cross-border.
        rapid_succession: True if velocity signal detected.
        merchant_category: Merchant category code.
        new_device: True if device is unrecognised.
        account_age_days: Age of account in days.
        failed_auth_attempts: Failed auth attempts before this transaction.
        previous_fraud_flag: True if account was previously flagged for fraud.
        label: Ground-truth audit label.
        timestamp: Transaction datetime. Hour extracted for transaction_hour.

    Returns:
        Dict representing one row of the transactions DataFrame.
    """
    country = random.choice(COUNTRIES_FOREIGN) if is_foreign else "India"
    return {
        "transaction_id": str(uuid.uuid4())[:12].upper(),
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "account_holder": random.choice(ACCOUNT_HOLDERS),
        "bank": random.choice(BANKS),
        "transaction_type": random.choice(TRANSACTION_TYPES),
        "amount": round(amount, 2),
        "currency": "INR",
        "avg_transaction_amount": round(avg_transaction_amount, 2),
        "merchant_name": _random_merchant_name(merchant_category),
        "merchant_category": merchant_category,
        "country": country,
        "is_foreign_transaction": is_foreign,
        "rapid_succession": rapid_succession,
        "transaction_hour": timestamp.hour,
        "new_device": new_device,
        "account_age_days": account_age_days,
        "failed_auth_attempts": failed_auth_attempts,
        "previous_fraud_flag": previous_fraud_flag,
        "ip_address": _random_ip(is_foreign),
        "historical_label": label,
    }


def generate_transactions(n_records: int = 50) -> pd.DataFrame:
    """Generate a synthetic transactions DataFrame with mixed risk profiles.

    Split: 40% Legitimate, 30% Suspicious, 30% Likely Fraud.

    avg_transaction_amount by label:
        Legitimate  : ₹3,000–₹12,000  — amounts rarely exceed 3x
        Suspicious  : ₹8,000–₹25,000  — some will exceed 3x, some won't
        Likely Fraud: ₹1,000–₹8,000   — fraud amount is always a large multiple

    Args:
        n_records: Total records to generate. Defaults to 50.

    Returns:
        A pandas DataFrame with all columns required by the rule engine.
    """
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    start_date = datetime(2025, 6, 1)
    records = []

    # 20 LEGITIMATE
    for _ in range(20):
        day_offset = random.randint(0, 29)
        base_date = start_date + timedelta(days=day_offset)
        ts = _make_timestamp(base_date, random.randint(8, 22))
        avg_amt = round(random.uniform(*AVG_AMOUNT_BY_LABEL["Legitimate"]), 2)
        records.append(
            _make_transaction(
                amount=round(random.uniform(*AMOUNT_RANGE_LEGITIMATE), 2),
                avg_transaction_amount=avg_amt,
                is_foreign=False,
                rapid_succession=False,
                merchant_category=random.choice(MERCHANT_CATEGORIES_NORMAL),
                new_device=False,
                account_age_days=random.randint(180, 2000),
                failed_auth_attempts=0,
                previous_fraud_flag=False,
                label="Legitimate",
                timestamp=ts,
            )
        )

    # 15 SUSPICIOUS
    for _ in range(15):
        day_offset = random.randint(0, 29)
        base_date = start_date + timedelta(days=day_offset)
        hour = random.choice([random.randint(0, 5), random.randint(8, 22)])
        ts = _make_timestamp(base_date, hour)
        avg_amt = round(random.uniform(*AVG_AMOUNT_BY_LABEL["Suspicious"]), 2)
        records.append(
            _make_transaction(
                amount=round(random.uniform(*AMOUNT_RANGE_SUSPICIOUS), 2),
                avg_transaction_amount=avg_amt,
                is_foreign=random.choice([True, False]),
                rapid_succession=random.choice([True, False]),
                merchant_category=random.choice(
                    MERCHANT_CATEGORIES_NORMAL + MERCHANT_CATEGORIES_HIGH_RISK
                ),
                new_device=random.choice([True, False]),
                account_age_days=random.randint(15, 120),
                failed_auth_attempts=random.randint(0, 1),
                previous_fraud_flag=random.random() < 0.20,
                label="Suspicious",
                timestamp=ts,
            )
        )

    # 15 LIKELY FRAUD
    for _ in range(15):
        day_offset = random.randint(0, 29)
        base_date = start_date + timedelta(days=day_offset)
        ts = _make_timestamp(base_date, random.randint(0, 4))
        avg_amt = round(random.uniform(*AVG_AMOUNT_BY_LABEL["Likely Fraud"]), 2)
        records.append(
            _make_transaction(
                amount=round(random.uniform(*AMOUNT_RANGE_FRAUD), 2),
                avg_transaction_amount=avg_amt,
                is_foreign=True,
                rapid_succession=True,
                merchant_category=random.choice(MERCHANT_CATEGORIES_HIGH_RISK),
                new_device=True,
                account_age_days=random.randint(1, 20),
                failed_auth_attempts=random.randint(2, 5),
                previous_fraud_flag=random.random() < 0.70,
                label="Likely Fraud",
                timestamp=ts,
            )
        )

    df = pd.DataFrame(records)
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    return df


def main() -> None:
    """Generate and save the transactions dataset."""
    print("[INFO] Generating synthetic transaction dataset ...")
    df = generate_transactions()
    output_path = "transactions.csv"
    df.to_csv(output_path, index=False)
    print(f"[OK]   {len(df)} transactions written to '{output_path}'.")
    print("\n       Label distribution:")
    print(df["historical_label"].value_counts().to_string())
    print("\n       RULE_010 check — amount > 3x avg (by label):")
    df["_3x_check"] = df["amount"] > 3 * df["avg_transaction_amount"]
    print(df.groupby("historical_label")["_3x_check"].value_counts().to_string())
    print("\n       Amount range by label (INR):")
    print(
        df.groupby("historical_label")["amount"]
        .agg(["min", "max", "mean"]).round(0).to_string()
    )
    print("\n       Avg transaction amount range by label (INR):")
    print(
        df.groupby("historical_label")["avg_transaction_amount"]
        .agg(["min", "max", "mean"]).round(0).to_string()
    )


if __name__ == "__main__":
    main()