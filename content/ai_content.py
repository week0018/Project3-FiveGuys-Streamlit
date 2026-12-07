"""AI tab content -- the ONLY file to edit when the AI tab's text changes.

Structure and names follow Project3-Shiny-App/ai_module.R (its "CONTENT" block).
The UI code (sections/ai.py) only displays what is here.

Rules for this file:
  * Member text is the members' own wording, copied verbatim: do not edit it.
  * An empty string "" is shown as an empty box with the grey hint
    "To be written by the team" (as in the Shiny app).
  * Line breaks inside a text ("\n") are shown as line breaks.
"""

# Member names exactly as in the Shiny member / signature boxes (display order).
MEMBERS = ["Kim Seoyun", "Kim Tae Eun", "Lee Eunseo", "Yang Yoonyeong", "Keng Kit Wayne Wee"]

# Typed signature per member (Shiny: ai_signature <- setNames(ai_members, ai_members)).
SIGNATURE = {m: m for m in MEMBERS}

# Ethics statement: character-for-character the Shiny ai_statement (paste() joins the parts with a space).
STATEMENT = " ".join([
    "We understand the rules on data and AI use for this project, including following the license and privacy rules of",
    "every dataset we used, understanding all of our code, and knowing that presenting AI output as our own work",
    "may be academic misconduct. We certify that we have followed all of them. Any violation is our responsibility,",
    "and we agree to receive an F in this course if we have not.",
])

# ---------------------------------------------------------------------------
# "What AI did / What we did": one pair of boxes per member -- verbatim member text.
# ---------------------------------------------------------------------------
USE = {
    "Kim Seoyun": {
        "ai": "AI served as a technical support tool throughout the project. It helped generate and modify R code, explore possible analytical approaches, and implement interactive features in the Shiny application. It also assisted with identifying coding errors, improving visualizations, and developing the title-similarity robustness check.",
        "we": "I took responsibility for shaping the research direction and making key analytical decisions throughout the project. I assessed whether the suggested methods were suitable for our data and research objectives, interpreted the findings beyond numerical results, and considered potential limitations in the analysis. I also reviewed and modified AI-generated code rather than relying on it directly. In addition, I decided how to present the findings, organized the analytical sections, and designed the overall user experience of the Shiny application.",
    },
    "Kim Tae Eun": {
        "ai": "AI assisted with movie data preprocessing, refining analytical methodologies, and generating R code for statistical analysis and visualization. It also supported the interpretation of analytical results, debugging, and the implementation of the Shiny application's UI and interactive features.",
        "we": "I refined the research questions and designed the overall analytical pipeline. I evaluated the validity of the criteria and methodologies used at each stage, considering not only quantitative results but also the meanings of the actual tags and the context in which the data was generated. I critically reviewed AI-generated outputs, refined the analytical direction, and determined the visualization strategies, application structure, and design to communicate the key findings effectively.",
    },
    "Lee Eunseo": {
        "ai": "AI supported the process by explaining how to download and preprocess the big data, identifying potential issues, and providing explanations and solutions when errors occurred. It also reviewed the EDA process and wrote code.",
        "we": "What I did was to design the overall EDA questions and analysis process, carry out the data download and preprocessing myself, and review and apply the AI's code and suggestions to fit our project.",
    },
    "Yang Yoonyeong": {
        "ai": "AI checked whether my ideas for the PCA analysis were feasible, drew several candidate versions of the 3D score maps I asked for, and checked whether the visualizations captured the analysis well enough.",
        "we": "I revised the PCA model and planned the new analysis: the three-part structure and the question of variance versus how well each PC separates the shoes. I generated the graphs in code, chose among the candidate versions, and checked the results and explanations against the real numbers.",
    },
    "Keng Kit Wayne Wee": {
        "ai": "AI helped me to work through unfamiliar aspects of Streamlit, understanding and applying the Shiny implementations and identifying technical issues during the implementation.",
        "we": "I worked on translating the analyses and Shiny application into the Python Streamlit application. I reviewed the existing Shiny implementations to better understand its analyses, interactions and visualisations to review and implement the code used to develop the Streamlit application. I made necessary adjustments across platforms to maintain consistency in the result, functionality and overall user experience.",
    },
}

# ---------------------------------------------------------------------------
# Reflection (one or two paragraphs) per member -- verbatim member text.
# ---------------------------------------------------------------------------
REFLECTION = {
    "Kim Seoyun": "Working on this project helped me understand that meaningful data analysis involves more than applying statistical methods or creating visualizations. I learned to question whether the analytical methods were appropriate for the data and whether the results genuinely supported our research questions. I also experienced the importance of balancing analytical accuracy with practical constraints, particularly when adjusting the robustness check due to computation time. Most importantly, I developed a better understanding of how to turn complex analytical results into clear and meaningful insights through interactive visualizations.",
    "Kim Tae Eun": "Through this project, I learned the importance of the entire analytical process, from defining research questions and designing appropriate methodologies to interpreting results, rather than simply visualizing data. I realized that instead of accepting AI-generated code and results without question, it is essential to understand and continuously evaluate the purpose and validity of each analytical step. I also learned that effectively communicating analytical findings requires considering not only the quality of individual visualizations but also the overall logical flow and the user's perspective.",
    "Lee Eunseo": "AI was useful for saving time on technical obstacles. Furthermore, by asking the AI questions about parts I didn't understand, I felt that I was learning on my own. I found it beneficial to receive assistance from AI in the process of materializing ideas when I knew what I needed to do and had established them myself.",
    "Yang Yoonyeong": "\n\n".join([          # two paragraphs
        "AI helped me turn ideas into working plots quickly. When I wanted to see whether a 3D score map separates the shoes better than PC1 and PC2, it drew several candidate versions for me to compare, and it set up the train/test split and the accuracy checks. It also failed in ways I had to catch. Its first version was much more complicated than I could explain, with LDA and many sub-tabs, so I cut it back to what our PCA analysis needed. Some of its explanations did not match the numbers at first, and its first guess about which photos the new method fixed turned out to be wrong, so I learned to check every claim against the actual results.",
        "On the PCA side, I learned that keeping PC1 is not automatically the best or most accurate choice. PC1 explains the most variance, but it mostly measures how dark a shoe is, and the best three-axis map (PC2, PC3, PC6) did not use it at all. Choosing PCs by how well they separate the categories, not by variance alone, raised test accuracy from 74.0% to 79.0%, and there is still room to improve. Applying PCA to real data took more flexibility than the theory suggested: I had to keep questioning the default choice and try other ways of using the same components.",
    ]),
    "Keng Kit Wayne Wee": "I learned through this project that building an interactive data application involves way more than just simply reproducing the outputs of an analysis. Working on the Streamlit implementation made me think about how the same analysis and visualisations are maintained on different frameworks to preserve the intended functionality and UI. I also gained a deeper understanding of how different parts of analysis: PCA, data processing, visualisation and app design fits in a complete app.",
}

# ---------------------------------------------------------------------------
# Individual contribution per member -- verbatim member text ("\n" = line break).
# ---------------------------------------------------------------------------
CONTRIBUTION = {
    "Kim Seoyun": "\n".join([
        "Examined relationships between movie dialogue, genre classifications, and tags to derive key findings.",
        "Designed and implemented a robustness check to investigate the potential influence of title similarity on genre agreement.",
        "Evaluated analytical outcomes and identified limitations to strengthen the interpretation of results.",
    ]),
    "Kim Tae Eun": "\n".join([
        "Led the in-depth analysis of the Beyond Genre movie data project and refined its research questions.",
        "Designed data preprocessing criteria and analytical methodologies.",
        "Reviewed and interpreted analytical results and identified key insights.",
        "Designed interactive visualizations and structured the Full Analysis page to communicate findings.",
        "Designed the overall Shiny application UI/UX and ensured visual consistency across tabs.",
    ]),
    "Lee Eunseo": "I was responsible for Data 2 (movie subtitles). I chose subtitles as the additional text dataset and linked it to MovieLens through IMDb IDs. I then ran the analysis (TF-IDF and SVD, an EDA of which movies have subtitles, and a comparison of genre, tags and dialogue against what viewers like together) and prepared the Data 2 tab.",
    "Yang Yoonyeong": "Built the PCA tab of the R Shiny app and added its explanations and analysis.",
    "Keng Kit Wayne Wee": "\n".join([
        "Developed and integrated the Python Streamlit version of the project based on the team's completed analyses and Shiny application.",
        "Reviewed the Shiny application and translated its structure, visualizations, and interactive features into Streamlit.",
        "Tested the Streamlit application against the Shiny version to check the consistency of analytical results, visualizations, and interaction and did the final integration and deployment.",
    ]),
}
