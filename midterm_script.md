# Midterm script (~5 min with pauses)

**1 · NYC Eviction Risk Predictor**
Hi everyone, I'm Sofiia. Here's the problem I'm working on: in New York, most tenants only get legal help once their eviction is already in court, and by then there's not much anyone can do. So I'm building a tool that spots buildings where an eviction is likely coming, so legal aid groups can get there first.

**2 · The midterm goals, checked off**
In my proposal, I said I'd have a working model and an API by now. Good news: both are done. I still have two data sources left to add, but most of it is in.

**3 · Four public sources**
So where does the data come from? It's all public. I've got over a hundred thousand past evictions, plus complaints people made to the city, violations from inspections, and basic info on almost every apartment building in New York. Put together, it's millions of rows.

**4 · Will this building see an eviction soon?**
The question I'm asking the model is pretty simple: is this building going to have an eviction in the next six months? To keep it honest, I trained it on older years and tested it on the most recent year, which it had never seen. I also left out the COVID years, because evictions were basically paused then.

**5 · Features in six groups**
To answer that, the model looks at the kind of things you'd expect: complaints, violations, past evictions, and what's going on in the neighborhood.

**6 · XGBoost beats every baseline**
So, does it work? Honestly, better than I expected. If a legal aid team took the model's top picks and went door to door, about nine out of ten of those buildings really did have an eviction.

**7 · Top-ranked buildings**
Even when the list gets a lot longer, most of the buildings on it still had an eviction. Picking at random barely works, and simple rules only get about half as many right. So the model is clearly doing better than the obvious approaches.

**8 · Buildings with no eviction yet**
This next part is the one I'm most excited about. Almost half of evictions happen in buildings that haven't had one recently, so you'd never see them coming from history alone. The model still catches those, almost twice as well as the simple approach.

**9 · Size is the strongest signal**
There's one catch I want to be upfront about. Bigger buildings just have more evictions, so size ends up mattering a lot. But even when I compare buildings of the same size, the model still comes out ahead. For the final, I want to predict risk per apartment, so smaller buildings don't get overlooked.

**10 · Every score comes with reasons**
A score on its own isn't very helpful, so every building also comes with the reasons behind it. Take this one in the Bronx: no evictions recently, but lots of complaints and violations. That's why the model flags it as high risk.

**11 · FastAPI backend**
All of this already runs through an API, and that's what the website will use for searching addresses and showing the map.

**12 · What changed**
A few things changed from my proposal. Two data sources got pushed to after the midterm. And I'm predicting actual evictions, not court filings, just because filing data isn't public.

**13 · Plan to the final**
Before the final, I want to fix the building-size issue, add the missing data, and build the actual website with a map, so people can really use it.

**14 · Closing**
So that's where I am. The model is really accurate at the top of the list, and it finds buildings people would otherwise miss. Thanks for listening!
