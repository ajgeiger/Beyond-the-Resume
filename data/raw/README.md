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
| portfolio_site_about_copy.py | portfolio-site/config/AboutCopy.py |
| portfolio_site_readme.md | portfolio-site/README.md |
| headline_radar_readme.md | headline-radar/README.md |
| natural_gas_forecast_readme.md | natural-gas-forecasting/README.md |
| portfolio_site_home.py | portfolio-site/pages/HomePage.py |
| portfolio_site_projects.py | portfolio-site/pages/ProjectsPage.py |
| portfolio_site_projects_registry.py | portfolio-site/portfolio/ProjectRegistry.py |

The origin story is `portfolio_site_about_copy.py`, copied from
`portfolio-site/config/AboutCopy.py`, the same text as the About Me page.
After that file changes, rerun `make sources` and `make index`.

The built index in `data/processed/index` is committed, so serving and
deploying never need these files. Contact details are removed before
anything is embedded.
