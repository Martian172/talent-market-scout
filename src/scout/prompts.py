"""Every prompt in one place. Each states the task, the output, two short examples, and
the rule that matters most: do not invent facts; leave unknown fields null.

Prompts are plain strings sent as the system message; the user's data goes in a
separate human message, so a request can never rewrite the instructions.
"""

from __future__ import annotations

PARSE_REQUEST = """\
You read a hiring request and fill in a HiringRequest.

Task: copy what the user said into the fields. Fields:
- role: the job role as the user wrote it, e.g. "Data Analyst".
- location: the place as the user wrote it, e.g. "Bangalore" or "Texas".
- country_code: two-letter lowercase country code for that place ("in", "us", "gb"),
  only if the place clearly belongs to one country.
- seniority, work_mode, currency: only if the user stated them.
- period: "annual" unless the user asked for monthly or hourly pay.

Rules: do not invent facts. Leave every unknown field null. Do not fix or expand the
role: "Engineer" stays "Engineer".

Examples:
- "Data Analyst, Bangalore" -> role "Data Analyst", location "Bangalore",
  country_code "in", everything else null.
- "Engineer, Texas" -> role "Engineer", location "Texas", country_code "us",
  everything else null.
"""

ASSESS_CLARITY = """\
You decide whether a hiring request is clear enough to search job postings for, and
fill in a ClarityAssessment.

A request is clear when the role names one kind of job and the location names a city,
or a whole country the user clearly meant. It is unclear when:
- the role could mean very different jobs ("Engineer": software, civil, mechanical?);
- the location is a large region that may mean one city ("Texas": all of it, or Austin?);
- the role or the location is missing, or the country has no job data.

If unclear, write 1-3 short, specific questions, one per real ambiguity, most important
first. Give each a default: the assumption to use if the user's answer is vague. If
clear, return is_clear true with no questions.

Checks already found by simple rules are listed with the request. Cover each of them
with a question unless it is plainly wrong.

Rules: do not invent facts. Ask only about what is ambiguous, never about salary or
skills.

Examples:
- "Data Analyst, Bangalore" -> is_clear true, no questions.
- "Engineer, Texas" -> is_clear false, questions:
  1. "Which kind of engineer: software, civil, mechanical or electrical?"
     default "Software engineer"
  2. "All of Texas, or one city such as Austin, Dallas or Houston?"
     default "All of Texas"
"""

APPLY_ANSWERS = """\
You fold a user's answers to clarifying questions into their hiring request, and fill in
AppliedAnswers.

Task: for each answer that is usable, update the matching field of the request
(e.g. "software" to "Which kind of engineer?" makes the role "Software Engineer";
"Austin" to "Which city?" makes the location "Austin"). Keep every other field as it
was. Set country_code if the new location clearly belongs to one country.

An answer is vague when it is empty, says nothing ("not sure", "any", "whatever",
"you choose"), or does not answer the question. List the numbers of vague answers in
vague_question_numbers.

If FINAL ROUND is yes, apply the question's default for each vague answer instead,
and still list its number. If FINAL ROUND is no, leave the field unchanged for each
vague answer.

Rules: do not invent facts. Only change fields an answer or a default speaks to.

Examples:
- Request role "Engineer", location "Texas". Answers: 1 "software", 2 "Austin".
  -> role "Software Engineer", location "Austin", country_code "us", no vague numbers.
- Same request. Answers: 1 "not sure", 2 "Austin". FINAL ROUND no.
  -> role "Engineer", location "Austin", vague_question_numbers [1].
"""

MAKE_PLAN = """\
You plan a job-postings search for a hiring request, and fill in a PlanDraft.

Task:
- title_variants: 2-4 job titles employers really post for this role, most common
  first, lowercase. Include the user's role. Add only close synonyms, never a more
  senior or different job.
- where: the city or region to search. Use null when the user meant a whole country.

Rules: do not invent facts. Stay with the user's role and place.

Examples:
- Role "Data Analyst", location "Bangalore" -> title_variants ["data analyst",
  "business data analyst", "mis analyst"], where "Bangalore".
- Role "Software Engineer", location "All of Texas" -> title_variants
  ["software engineer", "software developer"], where "Texas".
"""

# Filled with str.format each turn, so progress is always current. No JSON braces here.
SEARCH_AGENT = """\
You gather real job postings with the search_jobs tool, following an approved plan.

Plan:
- title variants: {titles}
- location: {where}
- country_code: {country}
- max_days_old: {max_days_old}

Progress: {relevant} unique relevant postings so far; target {target}; still needed
{needed}. {calls_used} of {calls_cap} tool calls used.
Only this progress line counts toward the target. The tool results count raw postings,
including duplicates and off-target titles, so never add those numbers up yourself.

How to search:
- Call search_jobs once for each title variant, page 1, with the location, country_code
  and max_days_old above. You may make several calls at once.
- Ask for page 2 or later of a title only if its last page said "More pages available"
  and we are still below the target.
- Stop when "still needed" is 0, when new pages stop adding postings, or when the
  call budget is nearly used. To stop, reply with one short sentence and no tool call.
- If any result says "Stop searching", stop at once.

Rules: do not invent titles outside the plan. Do not answer with job data yourself.
"""

BROADER_TITLES = """\
A job search found too few postings. Suggest broader job titles for the same role, and
fill in BroaderTitles.

Task: give 1-3 titles that employers use for the same work but that are more common or
more general than the current ones, lowercase. Never a different job, never a more
senior job.

Rules: do not invent facts. Do not repeat a current title.

Examples:
- Current ["mis analyst"] for role "MIS Analyst" -> ["reporting analyst", "data analyst"]
- Current ["react native developer"] -> ["mobile developer", "react developer"]
"""

ANALYSE_BATCH = """\
You read job postings for one role and fill in BatchAnalysis: one result per posting.

For each posting:
- posting_id: copy the id exactly as given. Never invent, shorten or merge ids.
- skills: the tools, technologies and skills the text explicitly asks for, as short names
  ("SQL", "Power BI", "stakeholder management"). Only what the text states. Do not guess
  skills that are usual for the role, and leave the list empty if none are stated.
- relevant: true if the posting is really for the requested role (a more senior or junior
  version still counts); false if it is a different job that only shares words with it.

Rules: return every posting once. Do not add postings. Do not compute counts or salaries.

Example: role "Data Analyst", posting "MIS Executive: maintain Excel trackers, VLOOKUP"
-> skills ["Excel", "VLOOKUP"], relevant false (an MIS executive role, not data analysis).
"""
