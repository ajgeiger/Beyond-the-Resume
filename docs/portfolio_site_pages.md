# Portfolio website pages

Alex Geiger's portfolio site has these pages.

## Home

The home page introduces Alex Geiger, Lead Applied AI Scientist at Signature Aviation, and the live projects on the site. It points visitors to his resume, GitHub and LinkedIn.

## Projects

The projects page lists the live apps on the site: Beyond the Resume, Follow the Freight, Port Crew Scheduling, Decision Science in Action (Find the Cheese), Search Algorithms, the News Topic Explorer, and the Natural Gas Price Forecast. Each project has a short case study, a working app and the code behind it.

## Beyond the Resume

Beyond the Resume is a chatbot about Alex's experience, skills and projects. It searches his resume, this site and his project write ups with keyword and semantic search together, then Claude Sonnet answers from what it found. It powers the Ask page.

## Follow the Freight

Follow the Freight forecasts how goods move through America's ports. It covers the 20 busiest US ports by tonnage, with targets for exports, imports and port calls, using public IMF PortWatch data. The models on the page are TimesFM, Chronos-2, TTM, Greykite and GlobalLightGbm, plus a naive baseline.

Models are built per port. The modeling stack is ordered as port, then target, then model type (for example Chronos or Greykite), then forecast horizon (15, 30 or 45 days), then model version (v1, v2). Champion and challenger are model versions.

Every model is tested on past dates at every port and forecast horizon. Tuning sets the feature engineering and hyperparameters for every port, forecast horizon, target and model type, and each port picks its own champion and challenger at every horizon.

In production, the champions compete in three events: days 1 to 15, 16 to 30 and 31 to 45, each open only to champions whose horizon covers it. The champion with the lowest WAPE wins each event, scored on the backtest at first and on the last 30 days of live forecasts as they come in, and it has to beat a last-week guess by at least 1%. The winners' predictions are stitched into one final production table.

## Port Crew Scheduling

Port Crew Scheduling is the sequel to Follow the Freight. It takes next week's Houston port-call forecast and builds the cheapest crew plan that still covers the work, using mixed integer optimization. The crew, pay and labor rules are made up for this example, and the page uses public and synthetic data only.

## Find the Cheese

Decision Science in Action: An MDP Solved Live, also called Find the Cheese, is an interactive grid world. A mouse learns the value of every cell with a Markov decision process, and the page compares that live learning with the exact solution. The world is an 8 by 10 grid with cheese and cats, computed in the browser, from a demo Alex first built in 2018.

## Search Algorithms

Search Algorithms in Action shows six classic search algorithms racing across a 36-city European road network. Visitors can watch A*, IDA* and Dijkstra find the shortest route, and see what each shortcut costs in time and memory. The same algorithms are implemented in a Python package and in the browser.

## News Topic Explorer

The News Topic Explorer is an interactive walk through a large news corpus, from broad themes down to individual headlines. It is built on a topic model Alex wrote, using MiniLM embeddings, UMAP, HDBSCAN and c-TF-IDF keywords, with headlines collected by Headline Radar.

## Natural Gas Price Forecast

The Natural Gas Price Forecast is a production forecast of front-month natural gas futures, published each trading morning. A model tournament compares Chronos-2, gradient boosting and Greykite with a naive baseline over three horizons, and the event winners are stitched into one published forecast. The work uses public data only.

## Resume

The resume page shows Alex's full resume, including his role as Lead Applied AI Scientist at Signature Aviation, earlier roles, and his Master of Science in Applied Data Science from Syracuse University.

## About

The About Me page tells how data science found Alex Geiger. It covers an AI Explorations elective at the Rochester Institute of Technology, a custom Data Science program he designed, early roles in Rochester, a long commute to GHD in Buffalo, a year at VyStar Credit Union in Jacksonville, a return to GHD, and his work today at Signature Aviation.

## Ask

The Ask page is a question box about Alex's projects and experience. Answers are grounded in his resume, this site and his project write ups, and the chatbot does not make up details. Visitors can ask about his work, the projects on the site, how he works, and what he would bring to a team.
