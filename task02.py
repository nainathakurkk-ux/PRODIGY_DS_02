import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#  Dataset 
student_data = {
    'gender': ['female','male','female','male','female','male','female','male','male','female',
               'female','male','female','male','female','male','female','male','female','male',
               'female','male','female','male','female','male','female','male','female','male',
               'female','male','female','male','female','male','female','male','female','male',
               'female','male','female','male','female','male','female','male','female','male'],
    'race_ethnicity': ['group B','group C','group B','group A','group C','group B','group B','group B','group D','group B',
                       'group C','group D','group B','group A','group C','group B','group C','group D','group B','group C',
                       'group D','group A','group B','group C','group D','group B','group A','group C','group D','group B',
                       'group C','group A','group D','group B','group C','group D','group A','group B','group C','group D',
                       'group B','group C','group A','group D','group B','group C','group D','group A','group B','group C'],
    'parental_education': ["bachelor's degree","some college","master's degree","associate's degree","some college",
                           "associate's degree","some college","some college","high school","some college",
                           "associate's degree","some college","high school","some college","master's degree",
                           "associate's degree","some college","high school","bachelor's degree","some college",
                           "master's degree","some high school","associate's degree","some college","high school",
                           "bachelor's degree","some college","associate's degree","master's degree","some college",
                           "high school","some high school","bachelor's degree","associate's degree","some college",
                           "master's degree","some high school","high school","bachelor's degree","associate's degree",
                           "some college","high school","some high school","master's degree","bachelor's degree",
                           "associate's degree","some college","high school","some high school","master's degree"],
    'lunch': ['standard','standard','standard','free/reduced','standard','standard','standard','free/reduced',
              'free/reduced','free/reduced','standard','standard','standard','standard','standard','standard',
              'free/reduced','standard','standard','free/reduced','standard','standard','standard','free/reduced',
              'standard','standard','free/reduced','standard','standard','standard','free/reduced','standard',
              'standard','standard','free/reduced','standard','standard','free/reduced','standard','standard',
              'standard','free/reduced','standard','standard','standard','free/reduced','standard','standard',
              'free/reduced','standard'],
    'test_preparation': ['none','completed','none','none','none','none','completed','none','none','none',
                         'none','none','none','completed','none','none','none','none','completed','none',
                         'completed','none','none','none','completed','none','none','completed','none','none',
                         'none','none','completed','none','none','completed','none','none','none','completed',
                         'none','none','completed','none','none','completed','none','none','none','completed'],
    'math_score':    [72,69,90,47,76,71,88,40,64,38,58,40,65,78,50,89,18,46,84,58,
                      40,93,66,65,44,69,74,73,56,67,38,65,81,58,68,79,46,38,68,90,
                      62,55,76,68,71,56,73,50,41,82],
    'reading_score': [72,90,95,57,78,83,95,43,64,60,54,52,81,72,53,74,56,42,88,52,
                      74,90,69,75,56,78,80,79,62,72,44,72,78,58,74,82,50,44,74,88,
                      68,60,82,74,76,62,80,56,46,86],
    'writing_score': [74,88,93,44,75,78,92,39,67,50,52,43,73,70,58,71,44,38,90,48,
                      78,86,68,70,44,76,80,78,58,70,42,72,76,54,72,84,44,46,72,90,
                      66,58,78,72,74,60,78,52,42,84]
}

df = pd.DataFrame(student_data)

#  Step 1: Data Overview 
print("=" * 55)
print("STEP 1: RAW DATA OVERVIEW")
print("=" * 55)
print(df.head())
print("\nShape:", df.shape)
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())

#  Step 2: Data Cleaning 
df['average_score'] = (df['math_score'] + df['reading_score'] + df['writing_score']) / 3

print("\n" + "=" * 55)
print("STEP 2: AFTER CLEANING")
print("=" * 55)
print("Missing Values:\n", df.isnull().sum())
print("\nNew column 'average_score' added!")

#  Step 3: Basic Statistics 
print("\n" + "=" * 55)
print("STEP 3: BASIC STATISTICS")
print("=" * 55)
print(df[['math_score','reading_score','writing_score','average_score']].describe())
print("\nAverage score by gender:\n", df.groupby('gender')['average_score'].mean())
print("\nAverage score by lunch type:\n", df.groupby('lunch')['average_score'].mean())
print("\nAverage score by test preparation:\n", df.groupby('test_preparation')['average_score'].mean())
print("\nAverage score by parental education:\n", df.groupby('parental_education')['average_score'].mean().sort_values(ascending=False))

#  Plot 1: Score Distribution 
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col, color in zip(axes, ['math_score','reading_score','writing_score'], ['#3266ad','#E24B4A','#3B6D11']):
    sns.histplot(df[col], bins=10, ax=ax, color=color, kde=True)
    ax.set_title(col.replace('_', ' ').title())
    ax.set_xlabel('Score')
    ax.set_ylabel('Count')
plt.suptitle('Distribution of Scores', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('score_distribution.png', dpi=150)
plt.close()
print("\nscore_distribution.png saved!")

#  Plot 2: Scores by Gender 
plt.figure(figsize=(8, 5))
df_melted = df.melt(id_vars='gender', value_vars=['math_score','reading_score','writing_score'],
                    var_name='Subject', value_name='Score')
sns.boxplot(data=df_melted, x='Subject', y='Score', hue='gender', palette=['#D4537E','#3266ad'])
plt.title('Scores by Gender')
plt.xlabel('Subject')
plt.ylabel('Score')
plt.xticks([0,1,2], ['Math','Reading','Writing'])
plt.tight_layout()
plt.savefig('scores_by_gender.png', dpi=150)
plt.close()
print("scores_by_gender.png saved!")

#  Plot 3: Impact of Lunch Type 
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x='lunch', y='average_score', hue='lunch',
            palette={'standard':'#3B6D11','free/reduced':'#E24B4A'}, legend=False)
plt.title('Impact of Lunch Type on Average Score')
plt.xlabel('Lunch Type')
plt.ylabel('Average Score')
plt.tight_layout()
plt.savefig('lunch_vs_score.png', dpi=150)
plt.close()
print("lunch_vs_score.png saved!")

#  Plot 4: Impact of Test Preparation 
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x='test_preparation', y='average_score', hue='test_preparation',
            palette={'completed':'#3B6D11','none':'#E24B4A'}, legend=False)
plt.title('Impact of Test Preparation on Average Score')
plt.xlabel('Test Preparation Course')
plt.ylabel('Average Score')
plt.tight_layout()
plt.savefig('test_prep_vs_score.png', dpi=150)
plt.close()
print("test_prep_vs_score.png saved!")

#  Plot 5: Parental Education vs Score 
plt.figure(figsize=(10, 5))
order = df.groupby('parental_education')['average_score'].mean().sort_values(ascending=False).index
sns.barplot(data=df, x='parental_education', y='average_score', order=order, palette='Blues_d', hue='parental_education', legend=False)
plt.title('Average Score by Parental Education Level')
plt.xlabel('Parental Education')
plt.ylabel('Average Score')
plt.xticks(rotation=25, ha='right')
plt.tight_layout()
plt.savefig('parental_education_vs_score.png', dpi=150)
plt.close()
print("parental_education_vs_score.png saved!")

#  Plot 6: Correlation Heatmap 
plt.figure(figsize=(7, 5))
corr = df[['math_score','reading_score','writing_score','average_score']].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Heatmap of Scores')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150)
plt.close()
print("correlation_heatmap.png saved!")

print("\nDone! All 6 charts saved successfully.")