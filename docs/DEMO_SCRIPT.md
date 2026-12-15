# Demo Script (about 3 minutes)

A timed walkthrough for a screen recording with voice-over. A captioned recording of the same flow is in [`demo/ask_vidhya_demo.mp4`](demo/ask_vidhya_demo.mp4); use it as-is, or as a guide.

**Before recording:**
- Run `streamlit run app.py` once so the model is downloaded and the embedding cache is built.
- Reset the knowledge base: `git checkout data/knowledge_base.json`.
- Open the app at 100% zoom on the **Helpdesk** page. Matching settings should be at their defaults (threshold 0.40, α 0.75, margin 0.05, spelling on).

---

### 0:00 – 0:15 | Introduction

> "This is Vidhya, a campus helpdesk students can simply talk to. It answers from a curated knowledge base of 60 Q&As across six categories, understands rewording and typos, and declines questions it can't answer reliably. Everything runs locally with open-source models and no paid APIs."

Show the welcome screen: the greeting, the six topic cards and the popular questions. Click **Placements** to show its common questions.

### 0:15 – 0:40 | The brief's own example

Type `What companies usually recruit students from this college?`

> "The handbook entry is worded 'Which companies visit the campus for placements?', but it still matches. Under the answer are the two things the brief asks for: the category, Placements, and the match score. Related questions sit underneath."

Tap one of the related questions to show it's asked in one tap.

### 0:40 – 1:00 | Typos and paraphrases

Type `wat is minimun atendnce requird for exms?`

> "Four typos. Vidhya fixes them quietly and shows 'Showing results for…' like a search engine."

Type `Where can I lift weights or swim inside the university?`

> "Almost no words in common with the handbook. Keyword matching would miss this; the sentence embeddings match the meaning to the sports complex entry."

### 1:00 – 1:15 | Off-topic

Type `Can you book a flight ticket for me?`

> "The best match scores 0.36, below the 0.40 threshold, so instead of guessing it declines politely and points the student to the helpdesk office."

### 1:15 – 1:45 | Staff console: settings and matching details

Click **Staff console** in the top bar, then **Matching settings**.

> "Students never see this page. Staff can change the threshold, the semantic weight, the ambiguity margin and spelling correction live."

Switch on **Show matching details in the student chat**, go back to **Helpdesk**, type `wat is the hostle fee`, and open **Matching details** under the answer.

> "This shows why Vidhya answered: the top three matches with their semantic, TF-IDF and hybrid scores, the spelling fix 'hostle' to 'hostel', and the lemmas."

Switch matching details off again.

### 1:45 – 2:15 | Extending the knowledge base live

**Staff console → Knowledge base.** Click the *Placements* filter, tick the first row to show the full entry, then click *All*. Fill in **Add a new Q&A pair**:

- Category: *Campus Facilities*
- Question: `Is there a robotics club on campus?`
- Answer: `Yes. The Robotics Club meets every Friday at 5 PM in the Innovation Lab; join through the student activities portal.`
- Other ways to ask: `How can I join a robotics team?`

Click **Validate, save and re-index**.

> "It validated the entry, generated the ID CMP-011, saved it and rebuilt the index, with no restart and no code change."

Go back to **Helpdesk** and type `how do I join the robotics team?`.

### 2:15 – 2:50 | Evaluation

**Staff console → Evaluation**, click **Run live evaluation**.

> "The 36-question test set covers direct, reworded, misspelled, vague and off-topic questions. Overall accuracy is about 89%, the right answer is ranked first 96% of the time and is in the top 3 every time, and all eight off-topic questions are rejected."

Point at **Threshold sensitivity**: "0.40 is the most accurate setting that never answers an off-topic question." Scroll to **Error analysis**: "Every wrong answer is listed with a diagnosis. Most are informal paraphrases just under the threshold; the fix is to add those phrasings to the knowledge base."

(The numbers include the robotics entry added a minute ago. They match the README only if the run happens before adding it, or after resetting the KB.)

### 2:50 – 3:00 | Close

Open **How it works**.

> "The architecture, formulas and decision rules are here, with 43 passing tests and a full technical report in the repository. Thank you."

---

**Backup lines if something goes wrong:**
- If the model is still loading: "The first start downloads and caches the embeddings; after that, startup takes a couple of seconds."
- If a query surprises you: switch on matching details and explain the scores. Every decision can be explained, and that is the point of the design.
