import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

df = pd.read_csv("datasets/cleaned_career_data.csv")

Path("results").mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

questions = [f"Q{i}" for i in range(1, 11)]


def save_chart(name):
    plt.tight_layout()
    plt.savefig(f"results/{name}.png", dpi=200)
    plt.close()


# 1. Career preference distribution
career_counts = df["Career_Preference"].value_counts()

plt.figure(figsize=(10, 5))

career_counts.sort_values().plot(
    kind="barh",
    color=["#F59E0B", "#10B981", "#8B5CF6",
           "#06B6D4", "#2563EB"]
)

plt.title("Students' Preferred Career Fields")
plt.xlabel("Number of Students")

save_chart("career_distribution")


# 2. Average personality question responses
question_means = df[questions].mean()

plt.figure(figsize=(10, 5))

question_means.plot(
    kind="bar",
    color="steelblue"
)

plt.title("Average Personality Questionnaire Responses")
plt.ylabel("Average Response")
plt.ylim(0, 5)
plt.xticks(rotation=0)

save_chart("personality_distribution")


# 3. Personality responses by career
career_profiles = df.groupby(
    "Career_Preference"
)[questions].mean()

plt.figure(figsize=(12, 6))

sns.heatmap(
    career_profiles,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    vmin=1,
    vmax=5
)

plt.title("Personality Response Patterns by Career")
plt.xticks(rotation=0)
plt.yticks(rotation=0)

save_chart("career_personality_heatmap")


# 4. Semester-wise career preferences
semester_preferences = pd.crosstab(
    df["Semester"],
    df["Career_Preference"],
    normalize="index"
) * 100

semester_preferences.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 6),
    colormap="Set2"
)

plt.title("Semester-wise Career Preferences")
plt.xlabel("Semester")
plt.ylabel("Percentage of Students")
plt.xticks(rotation=0)

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

save_chart("semester_career_preferences")


# 5. Student age distribution
plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x="Age",
    bins=25,
    color="teal"
)

plt.title("Student Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Students")

save_chart("age_distribution")


# Save summary reports
career_counts.to_csv(
    "results/career_distribution.csv"
)

career_profiles.to_csv(
    "results/career_personality_profiles.csv"
)

semester_preferences.to_csv(
    "results/semester_preferences.csv"
)

question_means.to_csv(
    "results/personality_summary.csv"
)


# Display results
print("Career Preference Distribution:")
print(career_counts)

print("\nAverage Personality Responses by Career:")
print(career_profiles.round(2))

print("\nSemester-wise Career Preferences (%):")
print(semester_preferences.round(2))

print("\nEDA completed successfully!")
print("5 graphs and 4 summary CSV files saved.")