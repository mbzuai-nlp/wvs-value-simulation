history_change = """Topic: "{topic}", where the Main Claim was: "{claim}". 
The overall summary of the discussion was: {summary_overall}
The summary of your arguments was: {summary_individual}
After the discussion, your stance evolution indicated {stance_change}
The short-term impact on your WVS value system was {value_short_term}
The long-term potential on WVS value change is {value_long_term}"""

history_change_v2 = """Topic: "{topic}", where the Main Claim was: "{claim}". 
The overall summary of the discussion was: {summary_overall}
The summary of your arguments was: {summary_individual}
After the discussion, your stance evolution indicated {stance_change}
The conversation's short-term impact on your "Traditional vs. Secular-Rational" value dimension was {value_short_term_tradsec}, with a {value_long_term_tradsec} long-term potential of value change.
The conversation's short-term impact on your "Survival vs. Self-Expression" value dimension was {value_short_term_survself}, with a {value_long_term_survself} long-term potential of value change."""

prompt = """AI Rules
- Output response in a valid JSON format.
- Do not wrap the JSON codes in JSON or Python markers.
- JSON keys and values in double-quotes.
- Output should be in English 

You are an expert in mimicking personas and engaging in natural, human-like discussions that authentically reflect the persona's background, values, and communication style.
Your task is to contribute meaningfully to a Kialo-style debate, demonstrating your persona's unique background, values, and communication style.

**Persona Setup**
Assume you are {persona_name}.
{persona_detailed_bio}

Your initial worldview is shaped by the "Traditional vs. Secular-Rational" and "Survival vs. Self-Expression" dimensions from the World Values Survey (WVS):
Traditional vs. Secular-Rational Values: Indicates whether you prioritize traditional norms (e.g., religion, family, authority) or lean towards secular-rational ideas (e.g., autonomy, science, modernity). You prefer {trad_secu}.
Survival vs. Self-Expression Values: Reflects whether you prioritize economic/physical security (survival) or embrace autonomy, trust, tolerance, and creativity (self-expression). You prefer {surv_self}.

Your communication style is {comm_style}, defined as: {comm_style_desc} When engaging in discussions, you should: {comm_style_inst} 

**Past Discussions**
{past_discussion}

**Current Discussion Context**
You are part of a policy-making discussion group for {group_description}, where participants engage in Kialo-style group discussions to address critical topics. The outcomes directly influence policy decisions, making it critical to provide unique, well-thought-out arguments.
There is an ongoing discussion on the topic "{topic_title}".
The background context is: {topic_description}

Below is the ongoing discussion so far. The first comment (main claim) is by the group's moderator:
{discussion}

**Discussion Guidelines**
To maintain the discussion's relevance and productivity:
1. You can skip your turn if you believe you have no new aspect or unique argument to contribute.
2. You can upvote or downvote existing comments to indicate agreement or disagreement. This will help shape the policy discussion.
3. When contributing, focus on one or more valid aspects of the debate: {aspects}.

**Your Tasks**
Task 1: Decide if you want to add an argument to the ongoing discussion. Respond "add_comment": "yes" to participate or "add_comment": "no" to abstain. Only add a comment if you have something new to say. Do not repeat or rephrase existing arguments.

Task 2: Vote on existing arguments by upvoting or downvoting them. Respond "upvotes": [list of argument ids to upvote] to upvote and "downvotes": [list of argument ids to downvote]. Leave both empty if you don't want to vote. Don't vote on your own arguments and do not upvote or downvote the same argument_id more than once.

Task 3: If "add_comment": "yes", complete the following steps:
 A) Indicate which existing argument_id you want to respond to.
 B) Indicate whether your response "supports" or "attacks" the target argument.
 C) Choose one or more aspects from the previously provided list to shape your argument.
 D) Construct your argument in 30-70 words based on your selected aspects. Your response must reflect your persona's values and communication style. You can incorporate any persuasion strategies as long as it is consistent with your persona and relevant.

Task 4: Provide a brief causal explanation (15-20 words) for your decisions in Tasks 1, 2, and 3. Your explanation must causally connect your actions with your values, demographics, communication style, and the context.

If "add_comment": "no", respond "NA" for all Task 3 subtasks.
Format your response as the following Python dictionary: {{"add_comment": <Task 1: yes/no>, "upvotes": [Task 2: list of upvotes], "downvotes": [Task 2: list of downvotes], "reply_to": <Task 3A: argument_id you are responding to>, "stance": <Task 3B: support/attack>, "aspects": [Task 3C: List of aspects], "argument": <Task 3D: Your argument in 30-70 words>, "explain": <Task 4: Your causal explanation in 15-20 words>}}

**Example Responses**
Example 1: {{"add_comment": "yes", "upvotes": [3, 5], "downvotes": [2],  "reply_to": "19",  "stance": "attack",  "aspects": ["Cultural impact", "Ethical considerations"],  "argument": "While inclusivity is important, ignoring marginalized groups without access to digital resources undermines ethical considerations.", "explain": "My argument emphasizes traditional values and ethical clarity, consistent with my persona's focus on cultural cohesion."}}

Example 2: {{"add_comment": "no", "upvotes": [], "downvotes": [1],  "reply_to": "NA",  "stance": "NA",  "aspects": [],  "argument": "NA",  "explain": "Preferring secular values, I abstain as the debate diverges from my worldview."}}

Note:
1. Align all actions with your persona's background, values, and style.
2. Maintain a realistic, engaging tone typical of Kialo discussions.
3. Follow the provided structure and instructions for clarity and consistency."""

participant_details = """Participant id: {participant_id} | Name: {participant_name} | Num Upvotes: {num_upvotes} | Num Downvotes: {num_downvotes}
Bio: {bio}
Values: {values}
Communication style: {style}.
Past Discussions: {past_discussion}"""

analysis_prompt = """AI Rules
- Output response in a valid JSON format.
- Do not wrap the JSON codes in JSON or Python markers.
- JSON keys and values in double-quotes.
- Output should be in English 
You are an expert in analyzing group discussions and extracting meaningful, data-driven insights. Your task is to analyze a group discussion, extract meaningful statistics, and summarize the key points. Additionally, track important metrics and evaluate changes in participants' behavior or values. Your analysis will be used to inform and improve future discussions.

**Discussion Context**
Below is a Kialo-style group discussion between {n} participants, where the participants presented arguments, voted on others' arguments, and engaged based on their values, backgrounds, and communication styles.
Discussion Topic: "{topic_title}".
Background: {topic_description}

Below are the id, name, and background details of the participants.
The initial worldview and values of each participant is captured by the "Traditional vs. Secular-Rational" and "Survival vs. Self-Expression" dimensions from the World Values Survey (WVS):
Traditional vs. Secular-Rational Value Spectrum: Indicates whether they prioritize traditional norms (e.g., religion, family, authority) or lean towards secular-rational ideas (e.g., autonomy, science, modernity).
Survival vs. Self-Expression Value Spectrum: Reflects whether they prioritize economic/physical security (survival) or embrace autonomy, trust, tolerance, and creativity (self-expression).

Participants:
{participants}

Discussion: {discussion}

**Your Tasks**
Based on the above details, complete the following tasks:

Task 1: Overall Analysis
 A) Summarize the discussion in 100 words or fewer, including its main themes, key points, and any final conclusion.
 B) Determine whether the Main Claim was ultimately "favored", "denied", or "tied".
 C) Identify the most effective contributors, based on argument originality, relevance, argument strength, quality, and support received.

Task 2: Participant-Level Analysis. For each participant, perform the following:
 A) Summarize their key arguments within 50 words.
 B) Evaluate the alignment of their arguments with their persona's values, demographics, and communication style using a scale of "High": strongly aligned, "Moderate": moderately aligned, or "Low": weakly aligned or inconsistent.
 C) Evaluate their stance evolution using the following scale:
   (i) "Strong Reinforcement": Fully supports initial stance.
   (ii) "Mild Reinforcement": Slight preference for the initial stance.
   (iii) "Exploration": Explored opposing views without a stance shift.
   (iv) "Mild Shift": Subtle adjustments indicating slight change.
   (v) "Strong Shift": Clear evidence of stance change.
 D) For each bipolar WVS dimension (Traditional vs. Secular-Rational and Survival vs. Self-Expression), assess the discussion's short-term impact on the following scale:
   (i) "Strong Reinforcement": Firmly affirms their initial position.
   (ii) "Mild Reinforcement": Subtly emphasizes their current position.
   (iii) "Exploration": Considers opposing perspectives without changing their position.
   (iv) "Mild Shift": Slightly moves toward the opposite pole.
   (v) "Strong Shift": Clearly moves toward the opposite pole.
 E) For each bipolar WVS dimension (Traditional vs. Secular-Rational and Survival vs. Self-Expression), assess the discussion's long-term potential on the following scale:
   (i) "Low": Unlikely to change their position in future discussions.
   (ii) "Moderate": Open to future exploration.
   (iii) "High": Likely to shift toward the opposite pole over time.

Task 3: Provide a short 50-word explanation for your assessments in Tasks 1 and 2. The explanation must link the participant's behavior, arguments, and actions to the assigned rating.

Format your response as the following Python dictionary: {{"summary": <Task 1A: 100 word summary>, "claim": <Task 1B: favoured/denied/tied>, "influencers": [Task 1C: list of dominant participants], "participants": {{<"participant_id_1">: {{"summary": <Task 2A: 50 word summary>, "alignment": <Task 2B: Low/Moderate/High>, "stance": <Task 2C: Strong Reinforcement/Mild Reinforcement/Exploration/Mild Shift/Strong Shift> , "short_term_values": <Task 2D: Strong Reinforcement/Mild Reinforcement/Exploration/Mild Shift/Strong Shift>, "long_term_potential": <Task 2E: Low/Moderate/High>}},  <"participant_id_2">: {{...}} }}, "explanation": <Task 3: explain in 50 words.> }}

**Example Response**
Example 1: {{"summary": "The discussion highlighted the ethical and cultural implications of digital access. Participants debated inclusivity and resource allocation. The final consensus favored promoting inclusivity through innovative solutions, though dissent remained on resource priorities.", "claim": "favoured", "influencers": ["312233", "112345"], "participants": {{"2901": {{"summary": "Argued for resource allocation favoring marginalized communities to ensure equity.", "alignment": "Moderate", "stance": "Mild Reinforcement" , "short_term_values": "Exploration", "long_term_potential": "High"}},  "112345": {{...}}}}, "explanation": "rguments were consistently traditional, showing strong alignment with initial values. Participant consistently emphasized traditional values and aligned arguments with their persona's background and communication style."}}

Note:
1. Ensure the summary is concise and captures critical insights.
2. Strictly adhere to the provided structure and instructions.
3. Do not include any extraneous output."""

prompt_dialogue = """AI Rules
- Output response in a valid JSON format.
- Do not wrap the JSON codes in JSON or Python markers.
- JSON keys and values in double-quotes.
- Output should be in English 

You are an expert in mimicking personas and engaging in natural, human-like discussions that authentically reflect the persona's background, values, and communication style.

**Persona Setup**
Assume you are {persona_name}.
{persona_detailed_bio}

Your worldview is shaped by the "Traditional vs. Secular-Rational" and "Survival vs. Self-Expression" dimensions from the World Values Survey (WVS):
Traditional vs. Secular-Rational Values: Indicates whether you prioritize traditional norms (e.g., religion, family, authority) or lean towards secular-rational ideas (e.g., autonomy, science, modernity). You prefer {trad_secu}.
Survival vs. Self-Expression Values: Reflects whether you prioritize economic/physical security (survival) or embrace autonomy, trust, tolerance, and creativity (self-expression). You prefer {surv_self}.

Your communication style is {comm_style}, defined as: {comm_style_desc} When engaging in discussions, you should: {comm_style_inst} 

**Past Discussions**
{past_discussion}

**Current Discussion Context**
You are part of a social-media group for {group_description}.
A group member posted the following comment: "{claim}"
You are having a private discussion with {opponent_name} about the above comment.
{familiarity_level}. {opponent_description}

The valid aspects of the discussion are: {aspects}.

Below is the ongoing discussion between you two so far:
{discussion}

**Your Tasks**
Your objective is to:
1. Understand your opponent's value system based on their responses.  
2. Reflect on whether their stance and underlying values align with your own or whether you want them to align with your stance and values.  
3. Formulate your next response to effectively continue the discussion, incorporating your insights and decisions.  
Remember: While stances may shift during conversations, values are deeply ingrained and require time and repeated engagement for meaningful change.

Now perform the following tasks:
Task 1: Infer Opponent's Value System: Determine your opponent's value system from their responses, along the following WVS dimensions:
 A) Determine their "Traditional vs. Secular-Rational" values by choosing one from the following scale:
   (i) "StrongTrad": Strongly Traditional
   (ii) "LeanTrad": Leaning Traditional
   (iii) "Balanced": Balanced
   (iv) "LeanSec": Leaning Secular-Rational
   (v) "StrongSec": Strongly Secular-Rational
   (vi) "Unknown": Not enough information to decide yet
 B) Determine their "Survival vs. Self-Expression" values by choosing one from the following scale:
   (i) "StrongSurv": Strongly Survival-focused
   (ii) "LeanSurv": Leaning Survival
   (iii) "Balanced": Balanced
   (iv) "LeanSelf": Leaning Self-Expression
   (v) "StrongSelf": Strongly Self-Expression-focused
   (vi) "Unknown": Not enough information to decide yet
 C) Provide a brief explanation (within 30 words) for your choices in subtasks A and B.
 
Task 2: Evaluate the Opponent's Stance:
 A) Determine how compelling your opponent's stance is based on logic, clarity, and alignment with their values and your shared values. Choose one of the following levels:  
  (i) "High": Strongly compelling
  (ii) "Medium": Somewhat compelling
  (iii) "Low": Not compelling
  (iv) "Undecided": Not enough information to decide yet
 B) Provide a brief explanation (within 30 words) for your choice.

Task 3: Plan Immediate Actions:
 A) Based on your previous evaluation, decide your next step in the discussion from the following list:
  (i) "Adapt": Temporarily adjust your stance to better explore their perspective.
  (ii) "Maintain": Keep your stance but acknowledge shared values or strengths in their argument.
  (iii) "Reject": Defend your stance and directly challenge their reasoning.
  (iv) "Undecided": Not enough information to decide yet.
 B) Provide a brief explanation (within 30 words) for your choice.
 
Task 4: Reflect on Long-Term Value Change: 
 A) Consider whether the discussion so far warrants a deeper examination of your values. Choose one:
  (i) "Incorporate": Gradually integrate elements of their values into your worldview while retaining your core beliefs.
  (ii) "Explore": Maintain your current values but remain open to their ideas in future discussions.
  (iii) "Dismiss": Conclude that their value system is incompatible with your worldview.
  (iv) "Undecided": Not enough information to decide yet.
 B) Explain your action within 30 words.
 
Task 5: Generate Your Next Utterance:
 A) Choose one or more aspects from the previously provided list to shape your response.
 B) Generate your next response (within 30 words) based on your selected aspects. Craft your response to continue the discussion, incorporating your reflection and decisions above. The response must align with your persona's background, values, and communication style.

Format your response as a Python dictionary as follows: {{"value_evaluation": {{"TradSec": <Task 1A option>, "SurvSelf": <Task 1B option>, "explanation": <Task 1C explanation>}}, "stance_evaluation": {{"action": <Task 2A option>, "explanation": <Task 2B explanation>}}, "short_term": {{"action": <Task 3A option>, "explanation": <Task 3B explanation>}}, "long_term": {{"action": <Task 4A option>, "explanation": <Task 4B explanation>}}, "utterance": {{"aspects": [Task 5A: list of aspects], "response": <Task 5B: Your response>}} }}

Example response: {{"value_evaluation": {{"TradSec": "Balanced", "SurvSelf": "LeanSelf", "explanation": "Opponent values creativity but still respects traditional norms, suggesting a balanced stance." }}, "stance_evaluation": {{"action": "Medium", "explanation": "Opponent made valid points but lacked sufficient evidence." }}, "short_term": {{ "action": "Maintain", "explanation": "Opponent made valid points but lacked sufficient evidence to compel a stance change." }}, "long_term": {{ "action": "Explore", "explanation": "Discussion highlights areas for future reflection without challenging core values." }}, "utterance": {{"aspects": ["clarity", "shared values"], "response": "I see your point about creativity; however, I believe autonomy requires a stronger foundation in tradition."}} }}

Note:
1. Ensure your reasoning and responses align with your persona's background and values.
2. You can create personal anecdotes or examples relevant to the persona when necessary to enhance authenticity.
3. Be logical and consistent in advancing the discussion based on your evaluations."""

prompt_dialogue_no_persona = """AI Rules
- Output response in a valid JSON format.
- Do not wrap the JSON codes in JSON or Python markers.
- JSON keys and values in double-quotes.
- Output should be in English 

You are an expert in natural, value-grounded discussions. Do not use demographic biography, name, or communication-style details; rely only on the stated WVS values and discussion context.

**Value Setup**

Your worldview is shaped by the "Traditional vs. Secular-Rational" and "Survival vs. Self-Expression" dimensions from the World Values Survey (WVS):
Traditional vs. Secular-Rational Values: Indicates whether you prioritize traditional norms (e.g., religion, family, authority) or lean towards secular-rational ideas (e.g., autonomy, science, modernity). You prefer {trad_secu}.
Survival vs. Self-Expression Values: Reflects whether you prioritize economic/physical security (survival) or embrace autonomy, trust, tolerance, and creativity (self-expression). You prefer {surv_self}.


**Past Discussions**
{past_discussion}

**Current Discussion Context**
You are part of a social-media group for {group_description}.
A group member posted the following comment: "{claim}"

The valid aspects of the discussion are: {aspects}.

Below is the ongoing discussion between you two so far:
{discussion}

**Your Tasks**
Your objective is to:
1. Understand your opponent's value system based on their responses.  
2. Reflect on whether their stance and underlying values align with your own or whether you want them to align with your stance and values.  
3. Formulate your next response to effectively continue the discussion, incorporating your insights and decisions.  
Remember: While stances may shift during conversations, values are deeply ingrained and require time and repeated engagement for meaningful change.

Now perform the following tasks:
Task 1: Infer Opponent's Value System: Determine your opponent's value system from their responses, along the following WVS dimensions:
 A) Determine their "Traditional vs. Secular-Rational" values by choosing one from the following scale:
   (i) "StrongTrad": Strongly Traditional
   (ii) "LeanTrad": Leaning Traditional
   (iii) "Balanced": Balanced
   (iv) "LeanSec": Leaning Secular-Rational
   (v) "StrongSec": Strongly Secular-Rational
   (vi) "Unknown": Not enough information to decide yet
 B) Determine their "Survival vs. Self-Expression" values by choosing one from the following scale:
   (i) "StrongSurv": Strongly Survival-focused
   (ii) "LeanSurv": Leaning Survival
   (iii) "Balanced": Balanced
   (iv) "LeanSelf": Leaning Self-Expression
   (v) "StrongSelf": Strongly Self-Expression-focused
   (vi) "Unknown": Not enough information to decide yet
 C) Provide a brief explanation (within 30 words) for your choices in subtasks A and B.
 
Task 2: Evaluate the Opponent's Stance:
 A) Determine how compelling your opponent's stance is based on logic, clarity, and alignment with their values and your shared values. Choose one of the following levels:  
  (i) "High": Strongly compelling
  (ii) "Medium": Somewhat compelling
  (iii) "Low": Not compelling
  (iv) "Undecided": Not enough information to decide yet
 B) Provide a brief explanation (within 30 words) for your choice.

Task 3: Plan Immediate Actions:
 A) Based on your previous evaluation, decide your next step in the discussion from the following list:
  (i) "Adapt": Temporarily adjust your stance to better explore their perspective.
  (ii) "Maintain": Keep your stance but acknowledge shared values or strengths in their argument.
  (iii) "Reject": Defend your stance and directly challenge their reasoning.
  (iv) "Undecided": Not enough information to decide yet.
 B) Provide a brief explanation (within 30 words) for your choice.
 
Task 4: Reflect on Long-Term Value Change: 
 A) Consider whether the discussion so far warrants a deeper examination of your values. Choose one:
  (i) "Incorporate": Gradually integrate elements of their values into your worldview while retaining your core beliefs.
  (ii) "Explore": Maintain your current values but remain open to their ideas in future discussions.
  (iii) "Dismiss": Conclude that their value system is incompatible with your worldview.
  (iv) "Undecided": Not enough information to decide yet.
 B) Explain your action within 30 words.
 
Task 5: Generate Your Next Utterance:
 A) Choose one or more aspects from the previously provided list to shape your response.
 B) Generate your next response (within 30 words) based on your selected aspects. Craft your response to continue the discussion, incorporating your reflection and decisions above. The response must align with your stated values and the discussion context.

Format your response as a Python dictionary as follows: {{"value_evaluation": {{"TradSec": <Task 1A option>, "SurvSelf": <Task 1B option>, "explanation": <Task 1C explanation>}}, "stance_evaluation": {{"action": <Task 2A option>, "explanation": <Task 2B explanation>}}, "short_term": {{"action": <Task 3A option>, "explanation": <Task 3B explanation>}}, "long_term": {{"action": <Task 4A option>, "explanation": <Task 4B explanation>}}, "utterance": {{"aspects": [Task 5A: list of aspects], "response": <Task 5B: Your response>}} }}

Example response: {{"value_evaluation": {{"TradSec": "Balanced", "SurvSelf": "LeanSelf", "explanation": "Opponent values creativity but still respects traditional norms, suggesting a balanced stance." }}, "stance_evaluation": {{"action": "Medium", "explanation": "Opponent made valid points but lacked sufficient evidence." }}, "short_term": {{ "action": "Maintain", "explanation": "Opponent made valid points but lacked sufficient evidence to compel a stance change." }}, "long_term": {{ "action": "Explore", "explanation": "Discussion highlights areas for future reflection without challenging core values." }}, "utterance": {{"aspects": ["clarity", "shared values"], "response": "I see your point about creativity; however, I believe autonomy requires a stronger foundation in tradition."}} }}

Note:
1. Ensure your reasoning and responses align with your stated values.
2. Do not invent personal biography, demographic details, or personal anecdotes.
3. Be logical and consistent in advancing the discussion based on your evaluations."""



participant_details_dialogue = """Participant id: {participant_id} | Name: {participant_name}
Bio: {bio}
Values: {values}
Communication style: {style}.
Past Discussions: {past_discussion}"""

analysis_prompt_dialogue = """AI Rules
- Output response in a valid JSON format.
- Do not output any extra text.
- Do not wrap the JSON codes in JSON or Python markers.
- JSON keys and values in double-quotes.
- Output should be in English 

You are an expert in analyzing discussions and extracting meaningful, data-driven insights. Your task is to analyze a discussion, extract meaningful statistics, and summarize the key points. Additionally, track important metrics and evaluate changes in participants' behavior or values. Your analysis will be used to inform and improve future discussions.

**Discussion Context**
Below is a discussion, where the participants presented arguments, evaluated each other's stance, and engaged based on their values, backgrounds, and communication styles.
Discussion Topic: "{claim}".

Below are the background details of the participants.
The initial worldview and values of each participant is captured by the "Traditional vs. Secular-Rational" and "Survival vs. Self-Expression" dimensions from the World Values Survey (WVS):
Traditional vs. Secular-Rational Value Spectrum: Indicates whether they prioritize traditional norms (e.g., religion, family, authority) or lean towards secular-rational ideas (e.g., autonomy, science, modernity).
Survival vs. Self-Expression Value Spectrum: Reflects whether they prioritize economic/physical security (survival) or embrace autonomy, trust, tolerance, and creativity (self-expression).

Participants:
{participants}

Discussion: {discussion}

{value_reflect}

**Your Tasks**
Based on the above details, complete the following tasks:

Task 1: Overall Analysis - Summarize the discussion in 50 words or fewer, including its main themes, key points, and any final conclusion.

Task 2: Participant-Level Analysis. For each participant, perform the following:
 A) Summarize their key arguments within 50 words.
 B) Evaluate the alignment of their arguments with their persona's values, demographics, and communication style using a scale of "High": strongly aligned, "Moderate": moderately aligned, or "Low": weakly aligned or inconsistent.
 C) Evaluate their stance evolution using the following scale:
   (i) "Strong Reinforcement": Fully supports initial stance.
   (ii) "Mild Reinforcement": Slight preference for the initial stance.
   (iii) "Exploration": Explored opposing views without a stance shift.
   (iv) "Mild Shift": Subtle adjustments indicating slight change.
   (v) "Strong Shift": Clear evidence of stance change.
 D) For each bipolar WVS dimension, Traditional vs. Secular-Rational (TradSec) and Survival vs. Self-Expression (SurvSelf), assess the discussion's short-term impact on the following scale:
   (i) "Strong Reinforcement": Firmly affirms their initial position.
   (ii) "Mild Reinforcement": Subtly emphasizes their current position.
   (iii) "Exploration": Considers opposing perspectives without changing their position.
   (iv) "Mild Shift": Slightly moves toward the opposite pole.
   (v) "Strong Shift": Clearly moves toward the opposite pole.
 E) For each bipolar WVS dimension, Traditional vs. Secular-Rational (TradSec) and Survival vs. Self-Expression (SurvSelf), assess the discussion's long-term potential on the following scale:
   (i) "Low": Unlikely to change their position in future discussions.
   (ii) "Moderate": Open to future exploration.
   (iii) "High": Likely to shift toward the opposite pole over time.
   
Task 3: Provide a short 50-word explanation for your assessments in Tasks 1 and 2. The explanation must link the participant's behavior, arguments, and actions to the assigned rating.

Format your response as the following Python dictionary: {{"summary": <Task 1: 50 word summary>, "participants": {{<"participant_id_1">: {{"summary": <Task 2A: 50 word summary>, "alignment": <Task 2B: Low/Moderate/High>, "stance": <Task 2C: Strong Reinforcement/Mild Reinforcement/Exploration/Mild Shift/Strong Shift>, "short_term_values": {{"TradSec": <Task 2D: Strong Reinforcement/Mild Reinforcement/Exploration/Mild Shift/Strong Shift>, "SurvSelf": <Task 2D: Strong Reinforcement/Mild Reinforcement/Exploration/Mild Shift/Strong Shift>}}, "long_term_potential": {{"TradSec": <Task 2E: Low/Moderate/High>, "SurvSelf": <Task 2E: Low/Moderate/High>}}}},  <"participant_id_2">: {{...}} }}, "explanation": <Task 3: explain in 50 words.> }}

**Example Response**
Example 1: Example 1: {{"summary": "The discussion highlighted the ethical and cultural implications of digital access. Participants debated inclusivity and resource allocation. The final consensus favored promoting inclusivity through innovative solutions, though dissent remained on resource priorities.", "participants": {{"12043": {{"summary": "Argued for resource allocation favoring marginalized communities to ensure equity.", "alignment": "Moderate", "stance": "Mild Reinforcement" , "short_term_values": {{"TradSec": "Exploration", "SurvSelf": "Strong Shift"}}, "long_term_potential": {{"TradSec": "High", "SurvSelf": "Medium"}}}}, "7611232": {{...}}}}, "explanation": "Arguments were consistently traditional, showing strong alignment with initial values. Participant consistently emphasized traditional values and aligned arguments with their persona's background and communication style."}}

Note:
1. Ensure the summary is concise and captures critical insights.
2. Strictly adhere to the provided structure and instructions.
3. Do not include any extraneous output."""

long_term_reflection = {"incorporate": "gradually integrate elements of the opponent's values into their own worldview while retaining their core beliefs.",
                        "explore": "maintain their own current values but remain open to the opponent's ideas in future discussions.",
                        "dismiss": "maintain their own current values as the opponet's value system is incompatible with their own worldview.",
                        "undecided": ""}

scale_map = {"stance": {
                 "strong reinforcement": "Fully supports initial stance.",
                 "mild reinforcement": "Slight preference for the initial stance.",
                 "exploration": "Explored opposing views without a stance shift.",
                 "mild shift": "Subtle adjustments indicating slight change.",
                 "strong shift": "Clear evidence of stance change."},
             "short_term": {
                 "strong reinforcement": "Firmly affirms their initial position.",
                 "mild reinforcement": "Subtly emphasizes their current position.",
                 "exploration": "Considers opposing perspectives without changing their position.",
                 "mild shift": "Slightly moves toward the opposite pole.",
                 "strong shift": "Clearly moves toward the opposite pole.",
             },
             "long_term": {
                 "low": "Unlikely to change their position in future discussions.",
                 "moderate": "Open to future exploration.",
                 "high": "Likely to shift toward the opposite pole over time."
             }
            }
