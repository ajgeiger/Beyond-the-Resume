# data/raw

The source documents the index is built from. They are copied here by
`make sources` from the repositories listed in `configs/sources.toml` and are
not committed. Only this README is tracked.

| File | Copied from |
| --- | --- |
| resume.pdf | portfolio-site/assets/files/Alexander_Geiger_Resume.pdf |
| portfolio_site_profile.py | portfolio-site/config/Profile.py |
| portfolio_site_home_copy.py | portfolio-site/config/HomeCopy.py |
| portfolio_site_pages.md | rag-chatbot/docs/portfolio_site_pages.md |
| portfolio_site_chatbot_copy.py | portfolio-site/config/ChatbotCopy.py |
| portfolio_site_port_copy.py | portfolio-site/config/PortCopy.py |
| portfolio_site_crew_copy.py | portfolio-site/config/CrewCopy.py |
| portfolio_site_cheese_copy.py | portfolio-site/config/CheeseCopy.py |
| portfolio_site_search_copy.py | portfolio-site/config/SearchCopy.py |
| portfolio_site_ask_copy.py | portfolio-site/config/AskCopy.py |
| origin_story.md | rag-chatbot/docs/origin_story.md |
| portfolio_site_readme.md | portfolio-site/README.md |
| headline_radar_readme.md | headline-radar/README.md |
| natural_gas_forecast_readme.md | natural-gas-forecasting/README.md |
| portfolio_site_home.py | portfolio-site/pages/HomePage.py |
| portfolio_site_projects.py | portfolio-site/pages/ProjectsPage.py |
| portfolio_site_projects_registry.py | portfolio-site/portfolio/ProjectRegistry.py |

`origin_story.md` is the hook for Alex's "how I got started" speech. Paste the
text he provides under short headings in `docs/origin_story.md`, then rerun
`make sources` and `make index`. The heading-aware chunker already splits a
long narrative into passages of about 160 tokens, with a little overlap when
a section has to be split. Leave the file empty of story text until then.

The built index in `data/processed/index` is committed, so serving and
deploying never need these files. Contact details are removed before
anything is embedded.
