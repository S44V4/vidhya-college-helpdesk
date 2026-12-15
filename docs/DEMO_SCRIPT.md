# Demo Script (3.5 minutes)

A timed walkthrough for the 3–5 minute screen recording. A captioned recording of this flow is in [`demo/ask_vidhya_demo.mp4`](demo/ask_vidhya_demo.mp4); use it as-is, or as a guide for recording your own with voice-over.

**Before recording:**
- Run `streamlit run app.py` once so the model is downloaded and the embedding cache is built.
- Reset the knowledge base: `git checkout data/knowledge_base.json`.
- Open the app at 100% zoom with the sidebar expanded and the sliders at their defaults (threshold 0.40, α 0.75, margin 0.05, spelling on).
- Have a terminal ready in the project folder.

Every query below is a sample chip in the app, so nothing needs typing except where noted.

---

### 0:00 – 0:20 | Introduction

> "This is the VIDHYA college helpdesk. It answers student questions from a curated knowledge base of 60 Q&As across six categories. It uses a hybrid retriever, MiniLM sentence embeddings plus TF-IDF, with a confidence gate so it never guesses. Everything runs locally with open-source libraries, with no paid APIs."

Show the hero banner, the four tabs, the topic tiles, and the sidebar's *System status* panel (model name, 60 Q&As, 240 indexed phrasings).

### 0:20 – 0:45 | Direct question

Click the **Direct · What is the minimum attendance…** chip

> "A standard question. The answer card shows the category badge and a confidence of about 0.85, split into hybrid, semantic and TF-IDF scores, plus the latency, around 10 milliseconds."

Open **Top 3 matches** briefly: "These are the runners-up with their similarity bars."

### 0:45 – 1:15 | Paraphrase

Click the **Paraphrase · Where can I lift weights or swim…** chip

> "None of these words appear in the knowledge base question about sports and gym facilities. TF-IDF is low, around 0.14, but the semantic score of about 0.66 finds the right answer. This is why we need embeddings and not just keywords."

### 1:15 – 1:50 | Typos and the NLP trace

Click the **Typos · scholrship renewl cgpa critria** chip and expand **How I read your question**.

> "Here the query is full of typos. The preprocessor corrects each word against a vocabulary built from the knowledge base: scholrship to scholarship, renewl to renewal, critria to criteria, with similarity scores. Then it removes stopwords and lemmatises. Confidence is about 0.79."

Switch **Spelling correction** off in the sidebar and click the same chip again.

> "With correction off, the score drops sharply. In the benchmark, typo accuracy falls from 100% to 33%."

Switch spelling correction back on.

### 1:50 – 2:20 | Out of scope and ambiguity

Click the **Off-topic · What is the weather in Tokyo?** chip

> "Out of scope. The best score is about 0.11, well below the 0.40 threshold, so it gives a clear fallback instead of a wrong answer."

Click the **Off-topic · Can you book a flight ticket…** chip

> "This is the hardest negative. 'Ticket' pulls it towards hall tickets at 0.36, but that's still below the threshold. It's rejected, and it shows the closest topics."

Type `I quit the course before classes started. Do I get my money back?` and then click the *did you mean* button for the admission refund policy. For a shorter alternative, click the **Vague · fee refund** chip:

> "A two-word query. It picks the admission refund policy with about 0.69 confidence, and the Top 3 panel shows the other refund-related entries, revaluation fees and need-based aid, in case the student meant those."

### 2:20 – 2:50 | Extending the knowledge base live

Open the **Knowledge base** tab. Click the *Placements* filter chip, tick the first row to show the full entry, then click *All*. Fill in the **Add a new Q&A pair** form:

- Category: *Campus Facilities*
- Question: `Is there a robotics club on campus?`
- Answer: `Yes. The Robotics Club meets every Friday at 5 PM in the Innovation Lab; join through the student activities portal.`
- Alternate phrasing: `How can I join a robotics team?`

Click **Validate, save and re-index**.

> "It validated the entry, generated the ID CMP-011, saved it to the JSON file and rebuilt the index, with no restart and no code change."

Go back to the chat, type `how do I join the robotics team`, and show that it's answered.

### 2:50 – 3:25 | Evaluation dashboard

Open the **Evaluation** tab and click **Run live evaluation**.

> "The 36-query benchmark covers direct, paraphrase, typo, ambiguous and out-of-scope questions. Overall accuracy is about 89%, top-1 retrieval is 96%, Recall@3 is 100%, and every out-of-scope query is rejected."

Point at the **threshold sensitivity** chart:

> "This sweep justifies the threshold. 0.40 is the most accurate setting that still rejects every out-of-scope question. Going down to 0.35 starts answering the flight-ticket query."

Scroll to the **error analysis** table: "All four errors are in-scope paraphrases. Three were rejected just below the threshold, and one was ranked second. The fix is to add those phrasings to the knowledge base."

(The numbers include the robotics entry added a minute ago. They match the README only if the run happens before adding it, or after resetting the KB.)

### 3:25 – 3:30 | Close

> "It has 42 passing tests, and a full technical report and error analysis are in the docs folder. Thank you."

---

**Backup lines if something goes wrong:**
- If the model is still loading: "The first start downloads and caches the embeddings; after that, startup takes a couple of seconds."
- If a query surprises you: open the trace and the top 3 and explain the scores. The fact that every decision can be explained *is* the point of the design.
