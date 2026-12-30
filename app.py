import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="CareerCompass India",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE = Path(__file__).resolve().parent / "results"


def show_image(name):
    st.image(str(BASE / name), width="stretch")


def show_table(name):
    st.dataframe(
        pd.read_csv(BASE / name),
        hide_index=True
    )


# Header
st.title("🧭 CareerCompass India")

st.header(
    "Exploring Student Career Preferences "
    "Using Ensemble Machine Learning"
)

st.caption(
    "Machine Learning Internship | Task 10 | "
    "Voidmain Technologies"
)

st.divider()


# 1. Overview
st.header("1. Project Overview")

st.write(
    "This project explores engineering students' "
    "career preferences using personality questionnaire "
    "responses and ensemble machine learning."
)

a, b, c, d = st.columns(4)

a.metric("Students", "1,863")
b.metric("Career Categories", "5")
c.metric("Input Features", "10")
d.metric("Models Compared", "7")

st.info(
    "Dataset: SMIT Engineering Career Aspirations "
    "Dataset, Mendeley Data, 2026."
)

st.divider()


# 2. Career preference analysis
st.header("2. Student Career Preferences")

show_image("career_distribution.png")

st.subheader("Personality Questionnaire Responses")
show_image("personality_distribution.png")

st.subheader("Personality Patterns by Career")
show_image("career_personality_heatmap.png")

st.subheader("Semester-wise Career Preferences")
show_image("semester_career_preferences.png")

st.subheader("Student Age Distribution")
show_image("age_distribution.png")

st.caption(
    "Age and semester are used for descriptive "
    "analysis, not as prediction features."
)

st.divider()


# 3. Model workflow
st.header("3. Machine Learning Workflow")

a, b = st.columns(2)

a.metric("Training Records", "1,497")
b.metric("Testing Records", "366")

st.html("""
<style>
.cc-workflow {
    display:grid;
    grid-template-columns:repeat(3, minmax(0,1fr));
    gap:18px;
    margin:20px 0;
}

.cc-stage {
    border:1px solid #64748b;
    border-radius:14px;
    padding:22px;
    background:rgba(100,116,139,0.08);
}

.cc-stage h3 {
    color:#38bdf8;
    font-size:20px;
    margin-top:0;
}

@media(max-width:700px) {
    .cc-workflow {
        grid-template-columns:1fr;
    }
}
</style>

<div class="cc-workflow">
<div class="cc-stage">
<h3>Data Preparation</h3>
<p>1,863 survey responses</p>
<p>Remove personal information</p>
<p>Standardize career categories</p>
<p>Grouped train-test split</p>
</div>

<div class="cc-stage">
<h3>Model Development</h3>
<p>Baseline classification</p>
<p>Random Forest</p>
<p>AdaBoost &amp; Gradient Boosting</p>
<p>Soft Voting</p>
</div>

<div class="cc-stage">
<h3>Model Evaluation</h3>
<p>Five-fold cross-validation</p>
<p>Macro F1 model selection</p>
<p>Held-out testing</p>
<p>Final model comparison</p>
</div>
</div>
""")

st.success(
    "Zero overlapping personality response patterns "
    "between training and testing datasets."
)

st.divider()


# 4. Baseline models
st.header("4. Baseline Model Performance")

show_table("baseline_comparison.csv")

st.divider()


# 5. Ensemble models
st.header("5. Ensemble Learning Techniques")

a, b = st.columns(2)

with a:
    st.subheader("Random Forest")
    st.write(
        "Combines multiple decision trees "
        "to improve predictions."
    )

    st.subheader("AdaBoost")
    st.write(
        "Focuses on difficult training samples "
        "by adjusting their importance."
    )

with b:
    st.subheader("Gradient Boosting")
    st.write(
        "Builds models sequentially to "
        "correct previous prediction errors."
    )

    st.subheader("Soft Voting")
    st.write(
        "Combines predicted probabilities "
        "from multiple models."
    )

show_table("ensemble_comparison.csv")

st.divider()


# 6. Interactive validation comparison
st.header("6. Cross-Validation Comparison")

validation = pd.read_csv(
    BASE / "validation_comparison.csv"
)

metric = st.selectbox(
    "Select evaluation metric",
    [
        "Macro_F1",
        "Accuracy",
        "Balanced_Accuracy",
        "Training_F1"
    ]
)

chart_data = validation.sort_values(metric)

fig = px.bar(
    chart_data,
    x=metric,
    y="Model",
    orientation="h",
    color="Model",
    text_auto=".3f"
)

fig.update_layout(
    showlegend=False,
    height=450,
    xaxis_title=metric.replace("_", " "),
    yaxis_title=""
)

st.plotly_chart(fig)

st.divider()


# 7. Final evaluation
st.header("7. Final Model Evaluation")

st.success("Selected Model: Gradient Boosting")

a, b, c, d = st.columns(4)

a.metric("Accuracy", "45.08%")
b.metric("Macro Precision", "46.73%")
c.metric("Macro Recall", "29.16%")
d.metric("Macro F1", "29.40%")

show_table("final_model_comparison.csv")

show_image("final_model_comparison.png")

st.subheader("Confusion Matrix")
show_image("confusion_matrix.png")

st.subheader("Classification Report")

st.dataframe(
    pd.read_csv(
        BASE / "classification_report.csv",
        index_col=0
    )
)

st.divider()


# 8. Conclusion
st.header("8. Conclusion")

st.write("""
- Compared three baseline and four ensemble models.
- Implemented bagging, boosting and soft voting.
- Selected Gradient Boosting using cross-validation.
- Evaluated all models on held-out student records.
- Saved the selected machine learning model.
""")

st.warning(
    "The model predicts reported career preferences, "
    "not a student's actual career suitability. "
    "The dataset represents students from one "
    "institution, and prediction performance "
    "remains limited."
)

st.divider()
# 9. Career Selection and Future Development

st.header("9. Career Selection & Future Development")

st.write(
    "Explore educational pathways, important skills "
    "and career development opportunities based "
    "on your interests."
)

career_paths = {
    "Developer / Engineer": {
        "Education": "B.Tech CSE, IT, BCA or B.Sc Computer Science",
        "Skills": "Python, Java, SQL, Git and problem solving",
        "Career Opportunities": "Software Developer, Cloud Engineer, Data Engineer",
        "Learning Path": [
            "Learn programming fundamentals",
            "Practice data structures and databases",
            "Build real-world software projects",
            "Apply for internships and entry-level jobs"
        ]
    },

    "Research / Innovation": {
        "Education": "Engineering, Science, Mathematics or higher studies",
        "Skills": "Python, Mathematics, Statistics and Research",
        "Career Opportunities": "Research Assistant, Data Scientist, AI Engineer",
        "Learning Path": [
            "Develop strong subject knowledge",
            "Learn research and data analysis",
            "Build experimental projects",
            "Explore research internships and higher education"
        ]
    },

    "Cybersecurity Analyst": {
        "Education": "Computer Science, IT or Cybersecurity",
        "Skills": "Networking, Linux and Security Fundamentals",
        "Career Opportunities": "SOC Analyst, Security Analyst, Cloud Security Engineer",
        "Learning Path": [
            "Learn networking fundamentals",
            "Understand Linux and operating systems",
            "Practice in authorized security labs",
            "Build security projects and explore internships"
        ]
    },

    "Management / Coordination": {
        "Education": "BBA, B.Com, Engineering or MBA",
        "Skills": "Communication, Leadership, Excel and Business Analysis",
        "Career Opportunities": "Business Analyst, Project Coordinator, Operations Executive",
        "Learning Path": [
            "Improve communication skills",
            "Learn business and management fundamentals",
            "Develop teamwork and leadership",
            "Gain practical experience through internships"
        ]
    },

    "Design / Human Interaction": {
        "Education": "B.Des, Visual Design, Computer Science or related courses",
        "Skills": "Figma, UI/UX Design, Creativity and User Research",
        "Career Opportunities": "UI/UX Designer, Product Designer, User Researcher",
        "Learning Path": [
            "Learn design fundamentals",
            "Practice digital design tools",
            "Create a professional portfolio",
            "Explore design internships and projects"
        ]
    }
}

selected_career = st.selectbox(
    "Select a career path to explore",
    list(career_paths.keys())
)

career = career_paths[selected_career]

st.subheader(selected_career)

st.markdown("### 🎓 Educational Pathways")
st.write(career["Education"])

st.markdown("### 🛠️ Important Skills")
st.write(career["Skills"])

st.markdown("### 💼 Career Opportunities")
st.write(career["Career Opportunities"])

st.markdown("### 🚀 Career Development Roadmap")

for i, step in enumerate(career["Learning Path"], 1):
    st.markdown(f"**{i}.** {step}")

st.info(
    "Choose a career based on your interests, "
    "abilities, educational goals and learning "
    "preferences. Machine learning predictions "
    "should be used as guidance, not final decisions."
)

st.divider()

# Source
st.header("Dataset Source")

st.markdown(
    "[SMIT Engineering Career Aspirations Dataset]"
    "(https://data.mendeley.com/datasets/66j432kt4w/1)"
)

st.caption(
    "Contributor: Minakshi Roy | CC BY 4.0 | 2026"
)

st.caption("Developed by Madduluri Lokesh Kumar")