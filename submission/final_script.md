# Final presentation script

NYC Eviction Risk Predictor · about 10 minutes with the demo

**1. Intro**
Hi everyone, I'm Sofiia. My project is the NYC Eviction Risk Predictor. At the proposal it was an idea, at the midterm it was a model with an API, and now it's a working app with a public link. I'll go through what it does, how well it works on data it never saw, the checks I did to make sure it's not just picking big buildings, and then show you the app.

**2. The problem**
So the problem. Last year marshals in NYC carried out almost eighteen thousand residential evictions. And the way help works right now, legal aid and tenant groups usually find out once there's already a court case or a marshal's notice, and by then there's not much room left. But it doesn't come out of nowhere. Heat complaints nobody fixes, violations stacking up, who owns the building, what's happening on the block. That's all public, and it shows up months earlier. So the question was: can a model read those signals and tell outreach where to go first?

**3. What I built**
Here's what it is now. Every residential building in the city with three or more units gets a score, about 172 thousand buildings. You can search an address and see the score and why. There's a map of the higher-risk buildings. And there's an outreach list you can filter by borough, ZIP and size, and download for a canvassing day. It's built for people already doing outreach, like legal aid and tenant organizers. And it's about buildings, not people.

**4. Data**
The data is all public, from NYC Open Data. Evictions are what I'm predicting. 311 housing complaints and HPD violations are the early warning signs. And PLUTO gives me every building, how big it is, how old, and who owns it. Everything's joined on the building ID, the BBL. That makes about six million rows, one per building per quarter, each with 34 features.

**5. Task framing**
The question the model answers is simple: will this building see an eviction in the next six months? Every row only uses data up to that point, nothing from the future. I split by time, not randomly. Train on the past, then test on the most recent year it never saw, which is how it'd actually be used. I skipped the COVID moratorium years, and I left a one-quarter gap between splits so the labels don't overlap. And the metric I care about is precision at k: if a team gets the top 100 buildings this quarter, how many of them actually had an eviction?

**6. Models**
Here's how the models compare on that test year. Ranking by size or by a simple hand rule gets you to about 45 percent on the top 500. Logistic regression jumps to 66. XGBoost gets to 71, and 90 percent on the top 100. At the midterm I said I'd try a neural network, so I built a small one in PyTorch, and honestly it ties XGBoost, basically the same numbers. I kept XGBoost anyway, because it's just as accurate and it gives me exact reasons for each building, and the reasons are what people actually use.

**7. Result**
So the headline. Out of the 100 buildings it flags each quarter, about 90 actually had an eviction in the next six months. If you picked at random you'd get two and a half. And this is on the most recent year, which the model never saw while training.

**8. No eviction history**
The obvious worry is that it just flags buildings that already had evictions. But almost half of evictions last year happened in buildings with none in the two years before. On those buildings the model is about twice as precise as ranking by size, around 16 times better than random. And if I retrain it with no eviction history at all, it still works. So it's really picking up the complaints and violations, not just repeating the past.

**9. Building size**
Second worry: is it just picking big buildings? Size is the strongest signal, that's true, because the label is any eviction in the building, and a big building has way more chances. So I compared only buildings of similar size. The model wins in every band. In small 3 to 10 unit buildings it's about 13 times the base rate. At the midterm I said I'd fix the size issue for the final, so I added a size filter and a second model, which is next.

**10. Per-unit model**
So the per-unit model. Instead of "will this building have any eviction", it predicts how many, relative to how many apartments there are. When you rank that way, the list flips to mostly small buildings. Fewer of them have an eviction, but per apartment you knock on, you reach about four times as many. So they're good for different things: if you're working big buildings, use the default. If you're door-knocking, per unit makes more sense. In the app it's just a dropdown.

**11. Reasons behind a score**
Every score comes with reasons. This is a real building from the app, 2120 Tiebout Avenue in the Bronx. 75 units, no eviction in the last two years, but it's in the top one percent. And you can see why: over a hundred housing complaints last year, a neighborhood with a lot of evictions, and 152 hazardous violations. Those come from SHAP values, so it's what actually pushed the score up for this building, written with its own numbers.

**12. Live demo**
Now let me show you the actual app. [Open the link.] I'll search an address, say 2120 Tiebout Avenue. That's the building page we just saw. Now the map, you can see the clusters, a lot in the Bronx and central Brooklyn. Then the outreach list: I'll filter to Brooklyn and switch to per unit, and you can download it as a CSV. [Tip: open the link a minute before presenting, the free server takes a moment to wake up.]

**13. How it's built**
Quickly how it's built. One Python pipeline pulls the data, builds features, trains, and scores every building with its reasons. A FastAPI backend serves those scores, and the same server hosts the web app, which is plain HTML and JavaScript with a Leaflet map. It's deployed with Docker on a free host. The free tier only has 512 megs of memory, and my first version used about 510, so I had to slim it down to around 280.

**14. Limits**
A few honest limits. It predicts executed evictions, not filings, because filings aren't public, so it's seeing the end of the process. It only covers buildings with three or more units. And I didn't get to ownership sales, permits or rent burden, so those are next. The most important one: this scores buildings, not people. It only uses public building data, every score is explained, and it's meant to send help to tenants, not to screen them.

**15. Closing**
So to wrap up. This doesn't stop evictions by itself. What it does is find buildings that a simple eviction-history list would miss, explain why, and put that in a tool organizers can actually use, so limited legal help gets to people sooner. Thanks, happy to take questions.
