"""ISM2411 Capstone — IT Help Desk Tickets
Author: [Fulton Chowen]
Date: December 6, 2026

Business Questions:
1. Within each priority level, how do average satisfaction ratings compare
   for faster- and slower-resolved tickets?
2. Which months had the most High and Critical tickets combined, and how
   did their median resolution time change from month to month?
3. Which categories had the most total resolution hours, and did those
   categories also have the most tickets?
4. Which ticket categories generated the most client credits for missed
   deadlines, and which priority accounted for more credit dollars overall,
   High or Critical?
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = Path(__file__).resolve().parent / "data" / "capstone_it_helpdesk.csv"
df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()

print("\nMissing cells by column:")
print(df.isna().sum())

print("\nNumeric summary:")
print(df.describe())

print("\nExact duplicate rows:", df.duplicated().sum())

# Module 13 observations
#The following code counts exact duplicate rows:
#It came back with 40, meaning that it matched an earlier row in all the columns.
#
#I obtained the size of the data set by using df.shape.
# It returned (5000, 9), meaning 5,000 rows and 9 columns.
#
#To find the number of missing values in each column, I used df.isna().sum() method.
#t displayed 27 dates that were missing, 120 channels that were missing, and 702 that were missing.
# satisfaction scores.
#
#To verify the numbers in Resolution Hours, I used the function df.describe().
# The 50% row showed a median of 4.5 hours, and the max was 9,999 hours.
#That's the maximum which is really crazy high, so I should look at it before applying the column.
#
#I checked the output of df.info() to find out how pandas load each column and df.head()
#To view the first 5 lines. Opened Date and Billed Amount were
#both are text. The preview showed dollar signs and a negative
# amount written as -$140.47.

# ── 2. CLEAN ──────────────────────────────────────────────────
#Actually two distinct source records to appear as the same record.
df = df.drop_duplicates().copy()

#Standard names allow you to consistently refer to the same columns.
df.columns = df.columns.str.strip().str.lower().str.replace(r"\s+", "_", regex=True)

#The file has a combination of ISO dates, U.S. slash dates, and month names. Keep tickets
#with unknown dates for analyses which are not dependent upon date opened.
df["opened_date"] = pd.to_datetime(df["opened_date"], format="mixed", errors="coerce")

# Convert billed amounts to numeric dollars. Negative amounts are client
# credits for missed deadlines (8 hours for High, 4 hours for Critical).
# Keep the minus signs so the credits reduce net billing.
df["billed_amount"] = pd.to_numeric(
    df["billed_amount"].str.replace(r"[$,]", "", regex=True),
    errors="raise",
)

#Counting variants of the same word with different capitalizations and/or formatting as a single word.
df["category"] = df["category"].str.strip().str.title().replace(
    {"Hard Ware": "Hardware", "Netwrok": "Network"}
)

#Do not remove missing channel tickets from channel breakdowns.
df["channel"] = df["channel"].fillna("Unknown")

#A missing survey score is an indication that there was no response. Keep it blank so
#Average scores for satisfaction are only calculated using the scores that are given.

#Use's 9999 as a placeholder. The ticket is still used to add to counts and
#The duration of # billing totals is excluded from time statistics and is unknown.
df["resolution_hours"] = df["resolution_hours"].mask(
    df["resolution_hours"].eq(9999) | df["resolution_hours"].lt(0)
)

print("\nClean shape:", df.shape)
print("\nMissing Cells by Column:")
print(df.isna().sum())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Kept the year in each label so periods from different years are separate.
# Tickets with missing opening dates have no month or quarter.
df["opened_month"] = df["opened_date"].dt.to_period("M")
df["opened_quarter"] = df["opened_date"].dt.to_period("Q")

# Express client credits as positive dollar amounts for credit totals.
df["credit_amount"] = df["billed_amount"].clip(upper=0).abs()

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive statistics for cleaned tickets:")
print(df[["resolution_hours", "billed_amount", "satisfaction"]].describe())

print("\nTicket counts by category:")
print(df["category"].value_counts())

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Within each priority level, how do average satisfaction ratings compare
# for faster- and slower-resolved tickets?

charts_dir = DATA_FILE.parent.parent / "charts"
charts_dir.mkdir(exist_ok=True)


def save_chart(fig, filename):
    fig.tight_layout()
    fig.savefig(charts_dir / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


timed_tickets = df.dropna(subset=["resolution_hours"]).copy()
# I used the median resolution time for each priority to split tickets
# into two groups. Tickets without ratings still count toward that cutoff.
median_hours = timed_tickets.groupby("priority")["resolution_hours"].transform("median")
timed_tickets["speed_group"] = "Above median"
timed_tickets.loc[timed_tickets["resolution_hours"].le(median_hours), "speed_group"] = (
    "At or below median"
)
satisfaction = timed_tickets.groupby(["priority", "speed_group"])["satisfaction"].agg(
    average_score="mean", responses="count"
)
print("\nQuestion 1 — Satisfaction by priority and resolution time")
print(satisfaction.round(2))

scores = satisfaction["average_score"].unstack().reindex(
    index=["Low", "Medium", "High", "Critical"],
    columns=["At or below median", "Above median"],
)
fig, ax = plt.subplots(figsize=(8, 4.5))
scores.plot.bar(ax=ax, rot=0, color=["#176B87", "#BC712F"])
ax.set(title="Satisfaction by priority and resolution time",
       xlabel="Ticket priority", ylabel="Average satisfaction score (out of 5)", ylim=(0, 5.3))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
for bars in ax.containers:
    ax.bar_label(bars, fmt="%.2f", padding=3)
save_chart(fig, "q1_satisfaction_by_resolution_time.png")
# The biggest difference was for Critical tickets. Tickets resolved at or
# below that priority's median averaged 4.42 out of 5 (128 ratings), while
# tickets that took longer averaged 3.02 out of 5 (129 ratings).

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which months had the most High and Critical tickets combined, and how
# did their median resolution time change from month to month?
urgent_tickets = df[df["priority"].isin(["High", "Critical"])]
dated_urgent = urgent_tickets.dropna(subset=["opened_month"])
monthly = dated_urgent.groupby("opened_month").agg(
    tickets=("ticket_id", "size"), median_hours=("resolution_hours", "median")
)
print("\nQuestion 2 — Monthly High and Critical tickets")
print(monthly.round(2))
print("Urgent tickets with no opening month:", len(urgent_tickets) - len(dated_urgent))

months = monthly.index.astype(str)
positions = range(len(months))
fig, (count_ax, time_ax) = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
count_ax.bar(positions, monthly["tickets"], color="#176B87")
count_ax.set_ylabel("Tickets opened")
time_ax.plot(positions, monthly["median_hours"], color="#BC712F", marker="o")
time_ax.set_ylabel("Median resolution (hours)")
time_ax.set_xlabel("Opening month")
time_ax.set_xticks(positions, months, rotation=45, ha="right")
fig.suptitle("Monthly volume and resolution time for High and Critical tickets")
save_chart(fig, "q2_monthly_urgent_tickets.png")
# September and October 2025 tied for the most urgent tickets, with 150
# each. Median resolution time rose from 14.70 hours in September to 17.45
# hours in October, then fell to 6.70 hours in November.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Which categories had the most total resolution hours, and did those
# categories also have the most tickets?
workload = df.groupby("category").agg(
    tickets=("ticket_id", "size"), total_hours=("resolution_hours", "sum")
).sort_values("total_hours", ascending=False)
print("\nQuestion 3 — Ticket volume and total recorded resolution hours")
print(workload.round(1))

fig, (hours_ax, volume_ax) = plt.subplots(1, 2, sharey=True, figsize=(9, 5))
hours_ax.barh(workload.index, workload["total_hours"], color="#176B87")
hours_ax.set(xlabel="Total recorded resolution hours", ylabel="Ticket category")
hours_ax.invert_yaxis()
volume_ax.barh(workload.index, workload["tickets"], color="#BC712F")
volume_ax.set_xlabel("Ticket count")
fig.suptitle("Total resolution hours and ticket volume by category")
save_chart(fig, "q3_category_workload.png")
# Hardware had the most recorded resolution hours, with 15,124.6 across
# 647 tickets. Password Reset had the most tickets, with 921, and totaled
# 853.6 hours in recorded resolution time.

# ── BUSINESS QUESTION 4 ────────────────────────────────────────
# Which ticket categories generated the most client credits for missed
# deadlines, and which priority accounted for more credit dollars overall,
# High or Critical?
credits = urgent_tickets.groupby(["category", "priority"])["credit_amount"].sum().unstack(
    fill_value=0
).reindex(columns=["High", "Critical"], fill_value=0)
credits = credits.loc[credits.sum(axis=1).sort_values().index]
print("\nQuestion 4 — Missed-deadline credits by category and priority (USD)")
print(credits.assign(total=credits.sum(axis=1)).round(2))
print("Credit dollars by priority:")
print(credits.sum().round(2))

fig, ax = plt.subplots(figsize=(8, 5))
credits.plot.barh(stacked=True, ax=ax, color=["#176B87", "#BC712F"])
ax.set(title="Missed-deadline credits by category and priority",
       xlabel="Client credits (USD)", ylabel="Ticket category")
ax.legend(title="Priority", loc="lower right", frameon=False)
save_chart(fig, "q4_deadline_credits.png")
# Network had the highest credit total at $37,933.81. Across all categories,
# Critical tickets accounted for $58,141.37 in credits, compared with
# $53,851.17 for High tickets.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
CLEAN_FILE = DATA_FILE.with_name("clean_data.csv")
df.to_csv(CLEAN_FILE, index=False, date_format="%Y-%m-%d")
print("Clean data saved to {}".format(CLEAN_FILE))
