import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

# Load the dataset
data = pd.read_csv('../data/enrollments.csv')

# Assume the dataset has a 'courses' column with lists of courses
enrollments = data['courses'].apply(lambda x: x.split(','))

# Encode the enrollments
te = TransactionEncoder()
te_ary = te.fit(enrollments).transform(enrollments)
df = pd.DataFrame(te_ary, columns=te.columns_)

# Apply Apriori algorithm
frequent_itemsets = apriori(df, min_support=0.5, use_colnames=True)

# Generate association rules
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

print("Frequent Itemsets:")
print(frequent_itemsets)

print("\nAssociation Rules:")
print(rules)

# Save the rules
rules.to_csv('course_rules.csv', index=False)
