# IDEA / SHELF workshop collection, facilitator feedback reports, calibration scoring
# (Hemming et al. 2018 MEE 9:169-180 & PLOS ONE 13(6):e0198468), and RFC-4180 CSV,
# dual-version JSON (0.21 / 1.x), and Tables.jl I/O.

# ==============================================================================
# 1. Core Workshop & Question Data Model
# ==============================================================================

"""
    ElicitationQuestion(id, prompt; units="", lower=-Inf, upper=Inf,
                        target_confidence=0.80, scale=:linear, is_seed=false,
                        realization=nothing, notes="")

Immutable specification of a single elicited quantity (either a calibration seed question
with known `realization` or an unknown target question) inside an
[`ElicitationWorkshop`](@ref).

- `id`: unique question identifier (`Symbol` or `AbstractString`).
- `prompt`: wording presented to experts.
- `units`: measurement units (optional, e.g. `"%"`, `"individuals/ha"`).
- `lower`, `upper`: physical domain bounds satisfying `lower < upper`.
- `target_confidence`: common credible-interval level in `(0, 1)` used when rescaling IDEA
  four-step responses (default `0.80`).
- `scale`: rescaling transformation (`:linear` or `:logit` / `:log_odds`).
- `is_seed`: `true` if this is a calibration seed question for [`score_idea_panel`](@ref).
- `realization`: known true value (optional `Real`, required for scored seed questions).
- `notes`: optional facilitator or protocol notes.
"""
struct ElicitationQuestion
    id::Symbol
    prompt::String
    units::String
    lower::Float64
    upper::Float64
    target_confidence::Float64
    scale::Symbol
    is_seed::Bool
    realization::Union{Nothing, Float64}
    notes::String

    function ElicitationQuestion(
            id::Union{Symbol, AbstractString},
            prompt::AbstractString;
            units::AbstractString = "",
            lower::Real = -Inf,
            upper::Real = Inf,
            target_confidence::Real = 0.8,
            scale::Symbol = :linear,
            is_seed::Bool = false,
            realization::Union{Nothing, Real} = nothing,
            notes::AbstractString = ""
        )
        id_str = strip(String(id))
        !isempty(id_str) || throw(ArgumentError("question id must be non-empty"))
        p_str = strip(String(prompt))
        !isempty(p_str) || throw(ArgumentError("question prompt must be non-empty"))
        lo = Float64(lower)
        hi = Float64(upper)
        (!isnan(lo) && !isnan(hi) && lo < hi) ||
            throw(
            QuantileOrderError(
                :bounds, [lo, hi],
                "question bounds must satisfy lower < upper, got [$lo, $hi]"
            )
        )
        tc = Float64(target_confidence)
        (isfinite(tc) && 0.0 < tc < 1.0) ||
            throw(ArgumentError("target_confidence must lie strictly in (0, 1), got $target_confidence"))
        sc = if scale === :linear
            :linear
        elseif scale === :logit || scale === :log_odds
            :logit
        else
            throw(ArgumentError("scale must be :linear or :logit (or :log_odds), got :$scale"))
        end
        real_val = if realization === nothing
            nothing
        else
            r = Float64(realization)
            isfinite(r) ||
                throw(ArgumentError("realization must be finite, got $realization"))
            (lo <= r <= hi) ||
                throw(
                QuantileOrderError(
                    :realization, [lo, r, hi],
                    "realization $r lies outside question bounds [$lo, $hi]"
                )
            )
            r
        end
        return new(
            Symbol(id_str), String(prompt), String(units), lo, hi, tc, sc, is_seed,
            real_val, String(notes)
        )
    end
end

"""
    ExpertProfile(id; alias=nothing, domain="", notes="")

Immutable participant profile in an [`ElicitationWorkshop`](@ref).

When `alias` is `nothing` (default), [`ElicitationWorkshop`](@ref) automatically assigns a
unique anonymised code (`"E01"`, `"E02"`, …) used in anonymised Round 1 → Round 2
facilitator feedback reports ([`facilitator_feedback_report`](@ref)).
"""
struct ExpertProfile
    id::Symbol
    alias::Union{Nothing, String}
    domain::String
    notes::String

    function ExpertProfile(
            id::Union{Symbol, AbstractString};
            alias::Union{Nothing, AbstractString} = nothing,
            domain::AbstractString = "",
            notes::AbstractString = ""
        )
        id_str = strip(String(id))
        !isempty(id_str) || throw(ArgumentError("expert id must be non-empty"))
        al = alias === nothing ? nothing :
            (isempty(strip(String(alias))) ? nothing : String(strip(String(alias))))
        return new(Symbol(id_str), al, String(domain), String(notes))
    end
end

function _next_expert_alias(used::Set{String})
    k = 1
    while true
        cand = "E" * lpad(string(k), 2, '0')
        if !(cand in used)
            return cand
        end
        k += 1
    end
    return
end

"""
    ElicitationWorkshop(title, questions; experts=ExpertProfile[], protocol=:IDEA,
                        metadata=Dict{String,String}())

Structured container managing questions, participant profiles (with automatic anonymous
codes `"E01"`, `"E02"`, …), multi-round [`IDEAEstimate`](@ref) responses, qualitative
discussion rationales, and workshop metadata for IDEA and SHELF elicitation sessions.

Use [`record_response!`](@ref) or [`import_idea_csv!`](@ref) to add responses,
[`workshop_responses`](@ref) to query responses, [`facilitator_feedback_report`](@ref) and
[`render_feedback_markdown`](@ref) for Round 1 → Round 2 discussion handouts,
[`score_idea_panel`](@ref) for calibration scoring and performance-weighted aggregation,
and [`write_workshop_json`](@ref) / [`read_workshop_json`](@ref) for lossless persistence.
"""
struct ElicitationWorkshop
    title::String
    protocol::Symbol
    questions::Vector{ElicitationQuestion}
    experts::Vector{ExpertProfile}
    responses::Vector{IDEAEstimate}
    rationales::Dict{Tuple{Symbol, Symbol, Int}, String}
    metadata::Dict{String, String}

    function ElicitationWorkshop(
            title::AbstractString,
            questions::AbstractVector{ElicitationQuestion};
            experts::AbstractVector{ExpertProfile} = ExpertProfile[],
            protocol::Union{Symbol, AbstractString} = :IDEA,
            metadata::AbstractDict{<:AbstractString, <:AbstractString} = Dict{
                String,
                String,
            }()
        )
        t_str = strip(String(title))
        !isempty(t_str) || throw(ArgumentError("workshop title must be non-empty"))
        isempty(questions) &&
            throw(ArgumentError("workshop must contain at least 1 ElicitationQuestion"))
        qs = collect(ElicitationQuestion, questions)
        allunique(q.id for q in qs) ||
            throw(ArgumentError("question ids in ElicitationWorkshop must be distinct"))

        used_ids = Set{Symbol}()
        used_aliases = Set{String}()
        for e in experts
            e.id in used_ids &&
                throw(ArgumentError("duplicate expert id :$(e.id) in ElicitationWorkshop"))
            push!(used_ids, e.id)
            if e.alias !== nothing
                push!(used_aliases, e.alias)
            end
        end
        exps = ExpertProfile[]
        sizehint!(exps, length(experts))
        for e in experts
            al = if e.alias === nothing
                cand = _next_expert_alias(used_aliases)
                push!(used_aliases, cand)
                cand
            else
                e.alias
            end
            push!(exps, ExpertProfile(e.id; alias = al, domain = e.domain, notes = e.notes))
        end

        meta = Dict{String, String}(String(k) => String(v) for (k, v) in pairs(metadata))
        return new(
            String(title), Symbol(protocol), qs, exps, IDEAEstimate[],
            Dict{Tuple{Symbol, Symbol, Int}, String}(), meta
        )
    end
end

function _find_question(ws::ElicitationWorkshop, qid::Symbol)
    for q in ws.questions
        q.id === qid && return q
    end
    return nothing
end

function _ensure_expert!(ws::ElicitationWorkshop, expert_id::Symbol)
    for e in ws.experts
        e.id === expert_id && return e
    end
    used_aliases = Set{String}()
    for e in ws.experts
        e.alias !== nothing && push!(used_aliases, e.alias)
    end
    al = _next_expert_alias(used_aliases)
    prof = ExpertProfile(expert_id; alias = al)
    push!(ws.experts, prof)
    return prof
end

function _validate_and_normalize_response(q::ElicitationQuestion, est::IDEAEstimate)
    (est.low >= q.lower && est.high <= q.upper) ||
        throw(
        QuantileOrderError(
            :bounds, [est.low, est.high],
            "response [$(est.low), $(est.high)] for :$(q.id) lies outside question bounds [$(q.lower), $(q.upper)]"
        )
    )
    if isfinite(est.lower) && isfinite(q.lower) && est.lower != q.lower
        throw(
            QuantileOrderError(
                :bounds, [est.lower, q.lower],
                "response lower bound $(est.lower) does not match question :$(q.id) lower bound $(q.lower)"
            )
        )
    end
    if isfinite(est.upper) && isfinite(q.upper) && est.upper != q.upper
        throw(
            QuantileOrderError(
                :bounds, [est.upper, q.upper],
                "response upper bound $(est.upper) does not match question :$(q.id) upper bound $(q.upper)"
            )
        )
    end
    eff_lo = isfinite(est.lower) ? est.lower : q.lower
    eff_hi = isfinite(est.upper) ? est.upper : q.upper
    return IDEAEstimate(
        est.low, est.high, est.best, est.confidence; expert = est.expert,
        round = est.round, lower = eff_lo, upper = eff_hi, variable = est.variable
    )
end

"""
    record_response!(ws::ElicitationWorkshop, est::IDEAEstimate;
                     rationale="", overwrite=false) -> ElicitationWorkshop

Validate and record an expert's [`IDEAEstimate`](@ref) (and optional qualitative
`rationale` for the IDEA *Discuss* phase) into `ws`.

- Verifies that `est.variable` matches an [`ElicitationQuestion`](@ref) in `ws` and that
  `est` satisfies the question's physical support bounds (inheriting question bounds when
  `est.lower`/`est.upper` are infinite).
- Automatically registers previously unseen experts with the next sequential anonymous
  alias (`"E01"`, `"E02"`, …).
- Throws `ArgumentError` if a response already exists for `(est.expert, est.variable,
  est.round)` unless `overwrite = true`.
"""
function record_response!(
        ws::ElicitationWorkshop,
        est::IDEAEstimate;
        rationale::AbstractString = "",
        overwrite::Bool = false
    )
    q = _find_question(ws, est.variable)
    q === nothing &&
        throw(ArgumentError("unknown question :$(est.variable) in workshop \"$(ws.title)\""))
    norm_est = _validate_and_normalize_response(q, est)

    existing_idx = 0
    for i in eachindex(ws.responses)
        r = ws.responses[i]
        if r.expert === norm_est.expert && r.variable === norm_est.variable &&
                r.round == norm_est.round
            existing_idx = i
            break
        end
    end
    if existing_idx > 0 && !overwrite
        throw(ArgumentError("response already recorded for expert :$(norm_est.expert), question :$(norm_est.variable), round $(norm_est.round); pass overwrite=true to replace"))
    end

    _ensure_expert!(ws, norm_est.expert)
    if existing_idx > 0
        ws.responses[existing_idx] = norm_est
    else
        push!(ws.responses, norm_est)
    end

    key = (norm_est.expert, norm_est.variable, norm_est.round)
    rat = String(strip(String(rationale)))
    if !isempty(rat)
        ws.rationales[key] = rat
    elseif overwrite
        delete!(ws.rationales, key)
    end
    return ws
end

function _filter_responses(
        responses::AbstractVector{IDEAEstimate};
        question::Union{Nothing, Symbol, AbstractString} = nothing,
        round::Union{Nothing, Integer, Symbol} = nothing,
        expert::Union{Nothing, Symbol, AbstractString} = nothing
    )
    q_sym = question === nothing ? nothing : Symbol(question)
    e_sym = expert === nothing ? nothing : Symbol(expert)

    base = IDEAEstimate[]
    for r in responses
        (q_sym === nothing || r.variable === q_sym) || continue
        (e_sym === nothing || r.expert === e_sym) || continue
        push!(base, r)
    end

    if round === nothing
        return base
    elseif round isa Integer
        rv = Int(round)
        rv >= 1 || throw(ArgumentError("round must be >= 1 or :latest, got $round"))
        return IDEAEstimate[r for r in base if r.round == rv]
    elseif round === :latest
        best_round = Dict{Tuple{Symbol, Symbol}, Int}()
        for r in base
            k = (r.expert, r.variable)
            prev = get(best_round, k, 0)
            if r.round > prev
                best_round[k] = r.round
            end
        end
        return IDEAEstimate[
            r
                for r in base if r.round == best_round[(r.expert, r.variable)]
        ]
    else
        throw(ArgumentError("round must be nothing, an Integer >= 1, or :latest, got $round"))
    end
end

"""
    workshop_responses(ws::ElicitationWorkshop; question=nothing, round=nothing,
                       expert=nothing) -> Vector{IDEAEstimate}

Query recorded responses from `ws`, optionally filtered by `question`, `round` (an integer
round number or `:latest` to select each expert's most recent round per question), and
`expert`.
"""
function workshop_responses(
        ws::ElicitationWorkshop;
        question::Union{Nothing, Symbol, AbstractString} = nothing,
        round::Union{Nothing, Integer, Symbol} = nothing,
        expert::Union{Nothing, Symbol, AbstractString} = nothing
    )
    return _filter_responses(ws.responses; question, round, expert)
end

# ==============================================================================
# 2. Pure-Base RFC-4180 CSV, Dual-Version JSON (0.21 / 1.x), and Tables.jl I/O
# ==============================================================================

function _csv_escape(field::AbstractString)
    s = String(field)
    if occursin(',', s) || occursin('"', s) || occursin('\n', s) || occursin('\r', s)
        return "\"" * replace(s, "\"" => "\"\"") * "\""
    end
    return s
end

function _csv_write_row(io::IO, fields::AbstractVector{<:AbstractString})
    for i in eachindex(fields)
        i > 1 && print(io, ',')
        print(io, _csv_escape(fields[i]))
    end
    println(io)
    return nothing
end

function _parse_csv_rows(text::AbstractString)
    s = String(text)
    if startswith(s, "\ufeff")
        s = s[nextind(s, 1):end]
    end
    rows = Vector{String}[]
    cur_row = String[]
    buf = IOBuffer()
    in_quotes = false
    field_started = false
    n = lastindex(s)
    i = firstindex(s)

    while i <= n
        c = s[i]
        if in_quotes
            if c == '"'
                ni = nextind(s, i)
                if ni <= n && s[ni] == '"'
                    write(buf, '"')
                    i = nextind(s, ni)
                else
                    in_quotes = false
                    i = ni
                end
            else
                write(buf, c)
                i = nextind(s, i)
            end
        else
            if c == '"' && !field_started
                in_quotes = true
                field_started = true
                i = nextind(s, i)
            elseif c == ','
                push!(cur_row, String(take!(buf)))
                field_started = false
                i = nextind(s, i)
            elseif c == '\r' || c == '\n'
                push!(cur_row, String(take!(buf)))
                if !(length(cur_row) == 1 && isempty(cur_row[1]))
                    push!(rows, cur_row)
                end
                cur_row = String[]
                field_started = false
                ni = nextind(s, i)
                if c == '\r' && ni <= n && s[ni] == '\n'
                    i = nextind(s, ni)
                else
                    i = ni
                end
            else
                write(buf, c)
                field_started = true
                i = nextind(s, i)
            end
        end
    end

    in_quotes && throw(ArgumentError("unterminated quoted field in CSV"))
    rem = String(take!(buf))
    if field_started || !isempty(cur_row) || !isempty(rem)
        push!(cur_row, rem)
        if !(length(cur_row) == 1 && isempty(cur_row[1]))
            push!(rows, cur_row)
        end
    end
    return rows
end

function _format_bound(x::Float64)
    x == -Inf && return "-Inf"
    x == Inf && return "Inf"
    return string(x)
end

function _parse_bound(raw::AbstractString, default::Float64)
    s = strip(String(raw))
    isempty(s) && return default
    ls = lowercase(s)
    (ls == "-inf" || ls == "-infinity") && return -Inf
    (ls == "inf" || ls == "+inf" || ls == "infinity" || ls == "+infinity") && return Inf
    val = tryparse(Float64, s)
    val === nothing && throw(ArgumentError("cannot parse bound \"$raw\" as Float64"))
    return val
end

function _parse_float_field(raw::AbstractString, field::AbstractString, row_idx::Int)
    s = strip(String(raw))
    val = tryparse(Float64, s)
    val === nothing &&
        throw(ArgumentError("cannot parse $field=\"$raw\" as Float64 in CSV row $row_idx"))
    return val
end

"""
    write_idea_template_csv(path, ws::ElicitationWorkshop; round=1, expert=nothing) -> String

Write an RFC-4180 CSV IDEA questionnaire template for `ws` with columns
`expert,question_id,round,prompt,units,lower,upper,low,high,best,confidence,rationale`.

- If `expert` is specified, writes one row per question pre-populated with that expert ID.
- If `expert === nothing` and `ws.experts` is non-empty, writes rows for every registered
  expert and question; otherwise writes one row per question with a blank `expert` column.
"""
function write_idea_template_csv(
        path::AbstractString,
        ws::ElicitationWorkshop;
        round::Integer = 1,
        expert::Union{Nothing, Symbol, AbstractString} = nothing
    )
    rv = Int(round)
    rv >= 1 || throw(ArgumentError("round must be >= 1, got $round"))
    exp_list = if expert !== nothing
        String[String(expert)]
    elseif !isempty(ws.experts)
        String[String(e.id) for e in ws.experts]
    else
        String[""]
    end
    header = String[
        "expert", "question_id", "round", "prompt", "units", "lower", "upper",
        "low", "high", "best", "confidence", "rationale",
    ]
    open(String(path), "w") do io
        _csv_write_row(io, header)
        for exp_str in exp_list
            for q in ws.questions
                row = String[
                    exp_str, String(q.id), string(rv), q.prompt, q.units,
                    _format_bound(q.lower), _format_bound(q.upper), "", "", "", "",
                    "",
                ]
                _csv_write_row(io, row)
            end
        end
    end
    return String(path)
end

function _read_idea_csv_with_rationales(
        path::AbstractString;
        questions::Union{
            Nothing,
            AbstractVector{ElicitationQuestion},
        } = nothing,
        default_confidence::Real = 0.8,
        default_round::Integer = 1,
        strict::Bool = true
    )
    def_conf = Float64(default_confidence)
    (isfinite(def_conf) && 0.0 < def_conf < 1.0) ||
        throw(ArgumentError("default_confidence must lie strictly in (0, 1), got $default_confidence"))
    def_rnd = Int(default_round)
    def_rnd >= 1 ||
        throw(ArgumentError("default_round must be >= 1, got $default_round"))

    text = read(String(path), String)
    rows = _parse_csv_rows(text)
    isempty(rows) && throw(ArgumentError("CSV file \"$path\" is empty"))

    header = [lowercase(strip(h)) for h in rows[1]]
    col_idx = Dict{String, Int}()
    for (j, h) in enumerate(header)
        col_idx[h] = j
    end

    idx_expert = get(col_idx, "expert", 0)
    idx_qid = get(col_idx, "question_id", get(col_idx, "variable", 0))
    idx_low = get(col_idx, "low", 0)
    idx_high = get(col_idx, "high", 0)
    idx_best = get(col_idx, "best", 0)
    idx_conf = get(col_idx, "confidence", 0)
    idx_round = get(col_idx, "round", 0)
    idx_lower = get(col_idx, "lower", 0)
    idx_upper = get(col_idx, "upper", 0)
    idx_rat = get(col_idx, "rationale", 0)

    (idx_low > 0 && idx_high > 0 && idx_best > 0) ||
        throw(ArgumentError("CSV file \"$path\" must contain columns `low`, `high`, and `best`"))

    q_map = Dict{Symbol, ElicitationQuestion}()
    if questions !== nothing
        for q in questions
            q_map[q.id] = q
        end
    end

    estimates = IDEAEstimate[]
    rationales = String[]
    for r_num in 2:length(rows)
        row = rows[r_num]
        get_cell = let row = row
            j -> (j > 0 && j <= length(row)) ? strip(row[j]) : ""
        end
        s_low = get_cell(idx_low)
        s_high = get_cell(idx_high)
        s_best = get_cell(idx_best)

        if isempty(s_low) && isempty(s_high) && isempty(s_best)
            if strict
                throw(ArgumentError("blank unanswered row at CSV line $r_num; pass strict=false to skip unanswered rows"))
            end
            continue
        end
        if isempty(s_low) || isempty(s_high) || isempty(s_best)
            throw(ArgumentError("partially filled IDEA estimate at CSV line $r_num (low=\"$s_low\", best=\"$s_best\", high=\"$s_high\")"))
        end

        s_exp = get_cell(idx_expert)
        exp_sym = isempty(s_exp) ? :expert_1 : Symbol(s_exp)
        s_qid = get_cell(idx_qid)
        var_sym = isempty(s_qid) ? :parameter : Symbol(s_qid)
        q_meta = get(q_map, var_sym, nothing)

        v_low = _parse_float_field(s_low, "low", r_num)
        v_high = _parse_float_field(s_high, "high", r_num)
        v_best = _parse_float_field(s_best, "best", r_num)

        s_conf = get_cell(idx_conf)
        v_conf = if isempty(s_conf)
            q_meta === nothing ? def_conf : q_meta.target_confidence
        else
            _parse_float_field(s_conf, "confidence", r_num)
        end

        s_rnd = get_cell(idx_round)
        v_rnd = if isempty(s_rnd)
            def_rnd
        else
            parsed_r = tryparse(Int, s_rnd)
            parsed_r === nothing &&
                throw(ArgumentError("cannot parse round=\"$s_rnd\" as Int at CSV line $r_num"))
            parsed_r
        end

        def_lo = q_meta === nothing ? -Inf : q_meta.lower
        def_hi = q_meta === nothing ? Inf : q_meta.upper
        v_lo = _parse_bound(get_cell(idx_lower), def_lo)
        v_hi = _parse_bound(get_cell(idx_upper), def_hi)

        est = IDEAEstimate(
            v_low, v_high, v_best, v_conf; expert = exp_sym, round = v_rnd,
            lower = v_lo, upper = v_hi, variable = var_sym
        )
        rat = idx_rat > 0 && idx_rat <= length(row) ? String(strip(row[idx_rat])) : ""
        push!(estimates, est)
        push!(rationales, rat)
    end
    return estimates, rationales
end

"""
    read_idea_responses_csv(path; questions=nothing, default_confidence=0.80,
                            default_round=1, strict=true) -> Vector{IDEAEstimate}

Parse expert four-step IDEA responses from an RFC-4180 CSV file into a validated vector of
[`IDEAEstimate`](@ref)s. Handles quoted commas, embedded newlines, and escaped quotes.

When `strict = false`, completely blank unanswered template rows (empty `low`, `high`, and
`best`) are skipped cleanly while partially filled or invalid rows still raise typed errors.
"""
function read_idea_responses_csv(
        path::AbstractString;
        questions::Union{
            Nothing,
            AbstractVector{ElicitationQuestion},
        } = nothing,
        default_confidence::Real = 0.8,
        default_round::Integer = 1,
        strict::Bool = true
    )
    estimates, _ = _read_idea_csv_with_rationales(
        path; questions, default_confidence,
        default_round, strict
    )
    return estimates
end

"""
    import_idea_csv!(ws::ElicitationWorkshop, path; default_confidence=0.80,
                     default_round=1, strict=true, overwrite=false) -> Int

Import IDEA responses and qualitative rationales from an RFC-4180 CSV file into `ws`,
validating every row against `ws.questions` before mutating `ws`. Returns the number of
imported responses.
"""
function import_idea_csv!(
        ws::ElicitationWorkshop,
        path::AbstractString;
        default_confidence::Real = 0.8,
        default_round::Integer = 1,
        strict::Bool = true,
        overwrite::Bool = false
    )
    estimates, rationales = _read_idea_csv_with_rationales(
        path; questions = ws.questions,
        default_confidence,
        default_round, strict
    )
    # Pre-validate every row so a later bad row never partially mutates `ws`
    seen_keys = Set{Tuple{Symbol, Symbol, Int}}()
    existing_keys = Set{Tuple{Symbol, Symbol, Int}}(
        (r.expert, r.variable, r.round)
            for r in ws.responses
    )
    for est in estimates
        q = _find_question(ws, est.variable)
        q === nothing &&
            throw(ArgumentError("unknown question :$(est.variable) in CSV \"$path\""))
        _validate_and_normalize_response(q, est)
        k = (est.expert, est.variable, est.round)
        if !overwrite && (k in existing_keys || k in seen_keys)
            throw(ArgumentError("duplicate response for expert :$(est.expert), question :$(est.variable), round $(est.round); pass overwrite=true to replace"))
        end
        push!(seen_keys, k)
    end
    for i in eachindex(estimates)
        record_response!(ws, estimates[i]; rationale = rationales[i], overwrite)
    end
    return length(estimates)
end

"""
    write_idea_responses_csv(path, ws::ElicitationWorkshop; round=nothing) -> String
    write_idea_responses_csv(path, estimates::AbstractVector{IDEAEstimate}) -> String

Export recorded IDEA responses from a workshop (including question prompts, units, and
qualitative rationales) or a vector of [`IDEAEstimate`](@ref)s to an RFC-4180 CSV file.
"""
function write_idea_responses_csv(
        path::AbstractString,
        ws::ElicitationWorkshop;
        round::Union{Nothing, Integer, Symbol} = nothing
    )
    resps = workshop_responses(ws; round)
    q_map = Dict{Symbol, ElicitationQuestion}(q.id => q for q in ws.questions)
    header = String[
        "expert", "question_id", "round", "prompt", "units", "lower", "upper",
        "low", "high", "best", "confidence", "rationale",
    ]
    open(String(path), "w") do io
        _csv_write_row(io, header)
        for r in resps
            q = q_map[r.variable]
            rat = get(ws.rationales, (r.expert, r.variable, r.round), "")
            row = String[
                String(r.expert), String(r.variable), string(r.round), q.prompt,
                q.units, _format_bound(r.lower), _format_bound(r.upper),
                string(r.low), string(r.high), string(r.best),
                string(r.confidence), rat,
            ]
            _csv_write_row(io, row)
        end
    end
    return String(path)
end

function write_idea_responses_csv(
        path::AbstractString,
        estimates::AbstractVector{IDEAEstimate}
    )
    header = String[
        "expert", "question_id", "round", "lower", "upper", "low", "high",
        "best", "confidence",
    ]
    open(String(path), "w") do io
        _csv_write_row(io, header)
        for r in estimates
            row = String[
                String(r.expert), String(r.variable), string(r.round),
                _format_bound(r.lower), _format_bound(r.upper), string(r.low),
                string(r.high), string(r.best), string(r.confidence),
            ]
            _csv_write_row(io, row)
        end
    end
    return String(path)
end

function _json_encode_float(x::Float64)
    isnan(x) && return "NaN"
    x == Inf && return "Inf"
    x == -Inf && return "-Inf"
    return x
end

function _json_decode_float(v)
    v isa Real && return Float64(v)
    if v isa AbstractString
        s = strip(String(v))
        (s == "Inf" || s == "+Inf") && return Inf
        s == "-Inf" && return -Inf
        s == "NaN" && return NaN
        parsed = tryparse(Float64, s)
        parsed !== nothing && return parsed
    end
    return throw(ArgumentError("cannot decode JSON numeric value $v as Float64"))
end

"""
    write_workshop_json(path, ws::ElicitationWorkshop) -> String

Serialise an entire [`ElicitationWorkshop`](@ref) (questions, bounds including `±Inf`, seed
realizations, participant profiles and aliases, multi-round responses, qualitative
rationales, and metadata) to a lossless JSON file compatible with both `JSON` v0.21 and v1.x.
"""
function write_workshop_json(path::AbstractString, ws::ElicitationWorkshop)
    q_dicts = Dict{String, Any}[]
    for q in ws.questions
        push!(
            q_dicts,
            Dict{String, Any}(
                "id" => String(q.id), "prompt" => q.prompt,
                "units" => q.units, "lower" => _json_encode_float(q.lower),
                "upper" => _json_encode_float(q.upper),
                "target_confidence" => q.target_confidence,
                "scale" => String(q.scale), "is_seed" => q.is_seed,
                "realization" =>
                    q.realization === nothing ? nothing :
                    _json_encode_float(q.realization),
                "notes" => q.notes
            )
        )
    end
    e_dicts = Dict{String, Any}[]
    for e in ws.experts
        push!(
            e_dicts,
            Dict{String, Any}(
                "id" => String(e.id), "alias" => e.alias,
                "domain" => e.domain, "notes" => e.notes
            )
        )
    end
    r_dicts = Dict{String, Any}[]
    for r in ws.responses
        rat = get(ws.rationales, (r.expert, r.variable, r.round), "")
        push!(
            r_dicts,
            Dict{String, Any}(
                "expert" => String(r.expert),
                "variable" => String(r.variable), "round" => r.round,
                "low" => _json_encode_float(r.low),
                "high" => _json_encode_float(r.high),
                "best" => _json_encode_float(r.best),
                "confidence" => r.confidence,
                "lower" => _json_encode_float(r.lower),
                "upper" => _json_encode_float(r.upper),
                "rationale" => rat
            )
        )
    end
    payload = Dict{String, Any}(
        "schema" => "ExpertElicitation.ElicitationWorkshop/1.0",
        "title" => ws.title, "protocol" => String(ws.protocol),
        "metadata" => ws.metadata, "questions" => q_dicts,
        "experts" => e_dicts, "responses" => r_dicts
    )
    open(String(path), "w") do io
        JSON.print(io, payload, 2)
        return println(io)
    end
    return String(path)
end

"""
    read_workshop_json(path) -> ElicitationWorkshop

Deserialise an [`ElicitationWorkshop`](@ref) previously written by
[`write_workshop_json`](@ref), faithfully restoring `±Inf` bounds, `nothing` realizations,
`Symbol` identifiers, expert aliases, multi-round responses, rationales, and metadata.
"""
function read_workshop_json(path::AbstractString)
    raw = JSON.parsefile(String(path))
    raw isa AbstractDict ||
        throw(ArgumentError("workshop JSON \"$path\" must be a JSON object"))
    title = String(raw["title"])
    protocol = Symbol(String(get(raw, "protocol", "IDEA")))

    meta = Dict{String, String}()
    raw_meta = get(raw, "metadata", nothing)
    if raw_meta isa AbstractDict
        for (k, v) in pairs(raw_meta)
            meta[String(k)] = String(v)
        end
    end

    qs = ElicitationQuestion[]
    for qd in raw["questions"]
        real_raw = get(qd, "realization", nothing)
        real_val = real_raw === nothing ? nothing : _json_decode_float(real_raw)
        push!(
            qs,
            ElicitationQuestion(
                String(qd["id"]), String(qd["prompt"]);
                units = String(get(qd, "units", "")),
                lower = _json_decode_float(get(qd, "lower", "-Inf")),
                upper = _json_decode_float(get(qd, "upper", "Inf")),
                target_confidence = Float64(
                    get(
                        qd, "target_confidence",
                        0.8
                    )
                ),
                scale = Symbol(String(get(qd, "scale", "linear"))),
                is_seed = Bool(get(qd, "is_seed", false)),
                realization = real_val,
                notes = String(get(qd, "notes", ""))
            )
        )
    end

    exps = ExpertProfile[]
    for ed in get(raw, "experts", Any[])
        al_raw = get(ed, "alias", nothing)
        al = al_raw === nothing ? nothing : String(al_raw)
        push!(
            exps,
            ExpertProfile(
                String(ed["id"]); alias = al,
                domain = String(get(ed, "domain", "")),
                notes = String(get(ed, "notes", ""))
            )
        )
    end

    ws = ElicitationWorkshop(title, qs; experts = exps, protocol, metadata = meta)
    for rd in get(raw, "responses", Any[])
        est = IDEAEstimate(
            _json_decode_float(rd["low"]),
            _json_decode_float(rd["high"]),
            _json_decode_float(rd["best"]), Float64(rd["confidence"]);
            expert = String(rd["expert"]), round = Int(rd["round"]),
            lower = _json_decode_float(get(rd, "lower", "-Inf")),
            upper = _json_decode_float(get(rd, "upper", "Inf")),
            variable = String(
                get(
                    rd, "variable",
                    get(rd, "question_id", "parameter")
                )
            )
        )
        rat = String(get(rd, "rationale", ""))
        record_response!(ws, est; rationale = rat)
    end
    return ws
end

function _table_val_missing(v)
    return v === nothing || v === missing || (v isa AbstractString && isempty(strip(v)))
end

function _table_as_float(v, field::AbstractString)
    v isa Real && return Float64(v)
    v isa AbstractString && return _json_decode_float(v)
    return throw(ArgumentError("cannot interpret column `$field` value $v as Float64"))
end

"""
    idea_estimates_from_table(tbl; questions=nothing, default_confidence=0.80,
                              default_round=1) -> Vector{IDEAEstimate}

Convert any `Tables.jl`-compatible table `tbl` (such as a `NamedTuple` of vectors, a vector
of `NamedTuple`s, or an [`ElicitationWorkshop`](@ref)) containing `low`, `high`, and `best`
columns (and optionally `expert`, `question_id`/`variable`, `confidence`, `round`, `lower`,
`upper`) into a validated `Vector{IDEAEstimate}`.
"""
function idea_estimates_from_table(
        tbl;
        questions::Union{
            Nothing,
            AbstractVector{ElicitationQuestion},
        } = nothing,
        default_confidence::Real = 0.8,
        default_round::Integer = 1
    )
    Tables.istable(tbl) ||
        throw(ArgumentError("expected a Tables.jl-compatible table, got $(typeof(tbl))"))
    def_conf = Float64(default_confidence)
    (isfinite(def_conf) && 0.0 < def_conf < 1.0) ||
        throw(ArgumentError("default_confidence must lie strictly in (0, 1), got $default_confidence"))
    def_rnd = Int(default_round)
    def_rnd >= 1 || throw(ArgumentError("default_round must be >= 1, got $default_round"))

    q_map = Dict{Symbol, ElicitationQuestion}()
    if questions !== nothing
        for q in questions
            q_map[q.id] = q
        end
    end

    out = IDEAEstimate[]
    for row in Tables.rows(tbl)
        cnames = Tables.columnnames(row)
        cmap = Dict{Symbol, Symbol}(Symbol(lowercase(String(c))) => c for c in cnames)
        (haskey(cmap, :low) && haskey(cmap, :high) && haskey(cmap, :best)) ||
            throw(ArgumentError("table must contain columns :low, :high, and :best"))

        v_low = _table_as_float(Tables.getcolumn(row, cmap[:low]), "low")
        v_high = _table_as_float(Tables.getcolumn(row, cmap[:high]), "high")
        v_best = _table_as_float(Tables.getcolumn(row, cmap[:best]), "best")

        exp_sym = if haskey(cmap, :expert)
            ev = Tables.getcolumn(row, cmap[:expert])
            _table_val_missing(ev) ? :expert_1 : Symbol(ev)
        else
            :expert_1
        end
        q_col = haskey(cmap, :question_id) ? cmap[:question_id] :
            (haskey(cmap, :variable) ? cmap[:variable] : nothing)
        var_sym = if q_col !== nothing
            qv = Tables.getcolumn(row, q_col)
            _table_val_missing(qv) ? :parameter : Symbol(qv)
        else
            :parameter
        end
        q_meta = get(q_map, var_sym, nothing)

        v_conf = if haskey(cmap, :confidence)
            cv = Tables.getcolumn(row, cmap[:confidence])
            _table_val_missing(cv) ?
                (q_meta === nothing ? def_conf : q_meta.target_confidence) :
                _table_as_float(cv, "confidence")
        else
            q_meta === nothing ? def_conf : q_meta.target_confidence
        end

        v_rnd = if haskey(cmap, :round)
            rv = Tables.getcolumn(row, cmap[:round])
            _table_val_missing(rv) ? def_rnd : Int(rv)
        else
            def_rnd
        end

        v_lo = if haskey(cmap, :lower)
            lv = Tables.getcolumn(row, cmap[:lower])
            _table_val_missing(lv) ? (q_meta === nothing ? -Inf : q_meta.lower) :
                _table_as_float(lv, "lower")
        else
            q_meta === nothing ? -Inf : q_meta.lower
        end
        v_hi = if haskey(cmap, :upper)
            uv = Tables.getcolumn(row, cmap[:upper])
            _table_val_missing(uv) ? (q_meta === nothing ? Inf : q_meta.upper) :
                _table_as_float(uv, "upper")
        else
            q_meta === nothing ? Inf : q_meta.upper
        end

        push!(
            out,
            IDEAEstimate(
                v_low, v_high, v_best, v_conf; expert = exp_sym, round = v_rnd,
                lower = v_lo, upper = v_hi, variable = var_sym
            )
        )
    end
    return out
end

# ==============================================================================
# 3. Facilitator Feedback Reports (Hemming et al. 2018 MEE Discuss Phase)
# ==============================================================================

function _trimmed_mean(xs::AbstractVector{<:Real}, trim_fraction::Float64)
    (isfinite(trim_fraction) && 0.0 <= trim_fraction < 0.5) ||
        throw(ArgumentError("trim_fraction must lie in [0, 0.5), got $trim_fraction"))
    s = sort(Float64[Float64(x) for x in xs])
    n = length(s)
    k = floor(Int, trim_fraction * n)
    if 2 * k >= n
        k = max(0, div(n - 1, 2))
    end
    return mean(@view s[(k + 1):(n - k)])
end

function _iqr_outlier_flags(bests::Vector{Float64})
    n = length(bests)
    n < 4 && return collect(falses(n))
    q25 = Statistics.quantile(bests, 0.25)
    q75 = Statistics.quantile(bests, 0.75)
    iqr = q75 - q25
    lo_f = q25 - 1.5 * iqr
    hi_f = q75 + 1.5 * iqr
    return Bool[(b < lo_f || b > hi_f) for b in bests]
end

"""
    WorkshopFeedbackReport

Immutable facilitator summary for a single question and round during the IDEA *Discuss*
phase (Hemming et al. 2018, *Methods in Ecology and Evolution* 9:169–180), produced by
[`facilitator_feedback_report`](@ref).

Contains individual rescaled credible intervals (using anonymised aliases when
`anonymized == true`), group arithmetic mean, median, and trimmed mean, inter-expert best
estimate SD, mean interval width, Tukey 1.5×IQR outlier flags, and qualitative rationales.
Implements `Tables.jl` row access and renders to a facilitator handout via
[`render_feedback_markdown`](@ref).
"""
struct WorkshopFeedbackReport
    workshop_title::String
    question_id::Symbol
    prompt::String
    units::String
    round::Int
    target_confidence::Float64
    scale::Symbol
    anonymized::Bool
    labels::Vector{String}
    experts::Vector{Symbol}
    estimates::Vector{RescaledIDEAEstimate}
    rationales::Vector{String}
    group_mean_low::Float64
    group_mean_best::Float64
    group_mean_high::Float64
    group_median_low::Float64
    group_median_best::Float64
    group_median_high::Float64
    group_trimmed_mean_low::Float64
    group_trimmed_mean_best::Float64
    group_trimmed_mean_high::Float64
    trim_fraction::Float64
    best_sd::Float64
    mean_width::Float64
    outlier_flags::Vector{Bool}
end

"""
    facilitator_feedback_report(ws::ElicitationWorkshop, question_id; round=1,
                                target=nothing, scale=nothing, anonymize=true,
                                trim_fraction=0.1) -> WorkshopFeedbackReport
    facilitator_feedback_report(ws::ElicitationWorkshop; round=1, target=nothing,
                                scale=nothing, anonymize=true,
                                trim_fraction=0.1) -> Vector{WorkshopFeedbackReport}

Compute anonymised (or named) facilitator feedback summaries for Round 1 → Round 2 IDEA
group discussion (Hemming et al. 2018 *MEE*).

- Rescales every expert's interval to `target` confidence (defaulting to the question's
  `target_confidence`) on `scale` (`:linear` or `:logit`, defaulting to the question's
  `scale`).
- Computes group arithmetic mean, median, trimmed mean (`trim_fraction`, default `0.1`),
  inter-expert SD of best estimates, mean interval width, and Tukey 1.5×IQR outlier flags.
"""
function facilitator_feedback_report(
        ws::ElicitationWorkshop,
        question_id::Union{Symbol, AbstractString};
        round::Union{Integer, Symbol} = 1,
        target::Union{Nothing, Real} = nothing,
        scale::Union{Nothing, Symbol} = nothing,
        anonymize::Bool = true,
        trim_fraction::Real = 0.1
    )
    qid = Symbol(question_id)
    q = _find_question(ws, qid)
    q === nothing &&
        throw(ArgumentError("unknown question :$qid in workshop \"$(ws.title)\""))
    tf = Float64(trim_fraction)
    (isfinite(tf) && 0.0 <= tf < 0.5) ||
        throw(ArgumentError("trim_fraction must lie in [0, 0.5), got $trim_fraction"))

    resps = workshop_responses(ws; question = qid, round)
    isempty(resps) &&
        throw(ArgumentError("no responses recorded for question :$qid in round $round"))

    tgt = target === nothing ? q.target_confidence : Float64(target)
    sc = scale === nothing ? q.scale : scale
    alias_map = Dict{Symbol, String}()
    for e in ws.experts
        alias_map[e.id] = e.alias === nothing ? String(e.id) : e.alias
    end

    # Order responses consistently by workshop expert order
    exp_order = Dict{Symbol, Int}(e.id => i for (i, e) in enumerate(ws.experts))
    sort!(resps; by = r -> get(exp_order, r.expert, typemax(Int)))

    rescaled = RescaledIDEAEstimate[
        idea_four_step_rescale(r; target = tgt, scale = sc)
            for r in resps
    ]
    exps = Symbol[r.expert for r in resps]
    labels = String[
        anonymize ? get(alias_map, r.expert, String(r.expert)) :
            String(r.expert) for r in resps
    ]
    rats = String[get(ws.rationales, (r.expert, r.variable, r.round), "") for r in resps]

    lows = Float64[e.low for e in rescaled]
    bests = Float64[e.best for e in rescaled]
    highs = Float64[e.high for e in rescaled]
    widths = Float64[e.high - e.low for e in rescaled]

    rnd_out = round isa Integer ? Int(round) : maximum(r.round for r in resps)
    best_sd = length(bests) > 1 ? std(bests) : 0.0
    flags = _iqr_outlier_flags(bests)

    return WorkshopFeedbackReport(
        ws.title, q.id, q.prompt, q.units, rnd_out, tgt,
        rescaled[1].scale, anonymize, labels, exps, rescaled,
        rats, mean(lows), mean(bests), mean(highs), median(lows),
        median(bests), median(highs), _trimmed_mean(lows, tf),
        _trimmed_mean(bests, tf), _trimmed_mean(highs, tf), tf,
        best_sd, mean(widths), flags
    )
end

function facilitator_feedback_report(
        ws::ElicitationWorkshop;
        round::Union{Integer, Symbol} = 1,
        target::Union{Nothing, Real} = nothing,
        scale::Union{Nothing, Symbol} = nothing,
        anonymize::Bool = true,
        trim_fraction::Real = 0.1
    )
    reports = WorkshopFeedbackReport[]
    for q in ws.questions
        resps = workshop_responses(ws; question = q.id, round)
        isempty(resps) && continue
        push!(
            reports,
            facilitator_feedback_report(
                ws, q.id; round, target, scale, anonymize,
                trim_fraction
            )
        )
    end
    isempty(reports) &&
        throw(ArgumentError("no responses recorded in workshop \"$(ws.title)\" for round $round"))
    return reports
end

function _ascii_interval_line(
        label::String, lbl_w::Int, lo::Float64, best::Float64,
        hi::Float64, xmin::Float64, xmax::Float64, width::Int,
        suffix::String = ""
    )
    span = xmax - xmin
    pos = let xmin = xmin, span = span, width = width
        x -> span > 0.0 ? clamp(round(Int, (x - xmin) / span * (width - 1)) + 1, 1, width) :
            div(width + 1, 2)
    end
    chars = fill(' ', width)
    p_lo = pos(lo)
    p_best = pos(best)
    p_hi = pos(hi)
    for j in p_lo:p_hi
        chars[j] = '-'
    end
    chars[p_lo] = '['
    chars[p_hi] = ']'
    chars[p_best] = 'o'
    return rpad(label, lbl_w) * "  |" * String(chars) * "|" * suffix
end

"""
    render_feedback_markdown(report::WorkshopFeedbackReport; width=40) -> String
    render_feedback_markdown(reports::AbstractVector{WorkshopFeedbackReport};
                             width=40) -> String

Render one or more [`WorkshopFeedbackReport`](@ref)s as a GitHub-flavored Markdown
facilitator handout complete with summary tables, an ASCII credible-interval plot of width
`width` characters (comparing every anonymised expert against the group mean and median),
outlier annotations, and qualitative discussion rationales.
"""
function render_feedback_markdown(report::WorkshopFeedbackReport; width::Integer = 40)
    w = Int(width)
    w >= 10 || throw(ArgumentError("width must be >= 10, got $width"))
    io = IOBuffer()
    pct = Int(round(100.0 * report.target_confidence))
    println(io, "## Question: `", report.question_id, "` (Round ", report.round, ")")
    println(io)
    println(io, "**Prompt:** ", report.prompt)
    if !isempty(report.units)
        println(io, "**Units:** ", report.units)
    end
    println(
        io, "**Rescaled credible interval:** ", pct, "% (`:", report.scale,
        "`, anonymized=", report.anonymized, ")"
    )
    println(io)

    println(io, "### Group Summary")
    println(io)
    println(io, "| Statistic | Low | Best | High |")
    println(io, "| --- | ---: | ---: | ---: |")
    println(
        io, "| Arithmetic mean | ", _fmt_num(report.group_mean_low), " | ",
        _fmt_num(report.group_mean_best), " | ", _fmt_num(report.group_mean_high), " |"
    )
    println(
        io, "| Median | ", _fmt_num(report.group_median_low), " | ",
        _fmt_num(report.group_median_best), " | ", _fmt_num(report.group_median_high),
        " |"
    )
    trim_pct = Int(round(100.0 * report.trim_fraction))
    println(
        io, "| Trimmed mean (", trim_pct, "%) | ",
        _fmt_num(report.group_trimmed_mean_low), " | ",
        _fmt_num(report.group_trimmed_mean_best), " | ",
        _fmt_num(report.group_trimmed_mean_high), " |"
    )
    println(io)
    println(io, "- Inter-expert SD (`best`): ", _fmt_num(report.best_sd))
    println(io, "- Mean ", pct, "% interval width: ", _fmt_num(report.mean_width))
    println(io)

    println(io, "### Individual Rescaled Estimates")
    println(io)
    println(io, "| Expert | Low | Best | High | Width | Orig Conf | Flag |")
    println(io, "| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for i in eachindex(report.estimates)
        e = report.estimates[i]
        flag = report.outlier_flags[i] ? "OUTLIER" : ""
        println(
            io, "| ", report.labels[i], " | ", _fmt_num(e.low), " | ",
            _fmt_num(e.best), " | ", _fmt_num(e.high), " | ",
            _fmt_num(e.high - e.low), " | ",
            _fmt_num(100.0 * e.original_confidence; digits = 1), "% | ", flag, " |"
        )
    end
    println(io)

    # ASCII interval plot
    xmin = min(
        minimum(e.low for e in report.estimates), report.group_mean_low,
        report.group_median_low
    )
    xmax = max(
        maximum(e.high for e in report.estimates), report.group_mean_high,
        report.group_median_high
    )
    lbl_w = max(maximum(length(l) for l in report.labels), length("Group Median"))
    println(
        io, "### Credible Interval Plot (", pct,
        "% CI; `[---o---]` = `[low, best, high]`)"
    )
    println(io)
    println(io, "```text")
    for i in eachindex(report.estimates)
        e = report.estimates[i]
        suf = report.outlier_flags[i] ? " [OUTLIER]" : ""
        println(
            io,
            _ascii_interval_line(
                report.labels[i], lbl_w, e.low, e.best, e.high, xmin,
                xmax, w, suf
            )
        )
    end
    println(io, repeat(" ", lbl_w), "  +", repeat("-", w), "+")
    println(
        io,
        _ascii_interval_line(
            "Group Mean", lbl_w, report.group_mean_low,
            report.group_mean_best, report.group_mean_high, xmin, xmax,
            w
        )
    )
    println(
        io,
        _ascii_interval_line(
            "Group Median", lbl_w, report.group_median_low,
            report.group_median_best, report.group_median_high, xmin,
            xmax, w
        )
    )
    lo_s = _fmt_num(xmin; digits = 3)
    hi_s = _fmt_num(xmax; digits = 3)
    pad_axis = max(1, w + 2 - length(lo_s) - length(hi_s))
    println(io, repeat(" ", lbl_w), "  ", lo_s, repeat(" ", pad_axis), hi_s)
    println(io, "```")

    has_rat = any(!isempty(r) for r in report.rationales)
    if has_rat
        println(io)
        println(io, "### Expert Rationales")
        println(io)
        for i in eachindex(report.rationales)
            isempty(report.rationales[i]) && continue
            println(io, "- **", report.labels[i], "**: ", report.rationales[i])
        end
    end
    return String(take!(io))
end

function render_feedback_markdown(
        reports::AbstractVector{WorkshopFeedbackReport};
        width::Integer = 40
    )
    isempty(reports) &&
        throw(ArgumentError("reports must contain at least 1 WorkshopFeedbackReport"))
    io = IOBuffer()
    println(io, "# Workshop Feedback Report: ", reports[1].workshop_title)
    println(io)
    for i in eachindex(reports)
        i > 1 && println(io, "\n---\n")
        print(io, render_feedback_markdown(reports[i]; width))
    end
    return String(take!(io))
end

# ==============================================================================
# 4. Calibration Scoring & Performance-Weighted IDEA (Hemming et al. 2018 PLOS ONE)
# ==============================================================================

"""
    ExpertIDEAScore

Calibration, interval scoring, and Cooke performance-weight diagnostics for a single expert
across all seed questions in [`score_idea_panel`](@ref) (Hemming et al. 2018, *PLOS ONE*
13(6):e0198468).

Fields:
- `expert::Symbol`: expert identifier.
- `n_seeds::Int`: number of calibration seed questions scored.
- `empirical_coverage::Float64`: fraction of seed realizations falling inside `[low, high]`.
- `calibration_bias::Float64`: `empirical_coverage - target_confidence` (negative indicates
  overconfidence).
- `mean_interval_score::Float64`: mean strictly proper Winkler / Gneiting–Raftery interval
  score `S_α(l, u; y)` (lower is better).
- `mean_abs_error::Float64`: mean absolute error of `best` estimates against realizations.
- `cooke_calibration::Float64`: Cooke's χ² statistical-accuracy score on rescaled quantiles.
- `cooke_information::Float64`: Cooke's mean Shannon relative information on seed items.
- `performance_weight::Float64`: normalised Cooke-IDEA performance weight.
- `equal_weight::Float64`: baseline `1 / E` equal weight.
"""
struct ExpertIDEAScore
    expert::Symbol
    n_seeds::Int
    empirical_coverage::Float64
    calibration_bias::Float64
    mean_interval_score::Float64
    mean_abs_error::Float64
    cooke_calibration::Float64
    cooke_information::Float64
    performance_weight::Float64
    equal_weight::Float64
end

"""
    IDEATargetComparison

Side-by-side comparison of equal-weighted (arithmetic mean, median, trimmed mean) and
Cooke performance-weighted IDEA aggregation for a single target question, together with
fitted distribution-level `LinearPool`s (`equal_pool` and `perf_pool`) ready for
[`ElicitedPrior`](@ref) and `DecisionAnalysis.jl`.
"""
struct IDEATargetComparison
    question_id::Symbol
    prompt::String
    target_confidence::Float64
    scale::Symbol
    distribution_family::Symbol
    equal_mean_low::Float64
    equal_mean_best::Float64
    equal_mean_high::Float64
    median_low::Float64
    median_best::Float64
    median_high::Float64
    trimmed_mean_low::Float64
    trimmed_mean_best::Float64
    trimmed_mean_high::Float64
    perf_weighted_low::Float64
    perf_weighted_best::Float64
    perf_weighted_high::Float64
    equal_pool::LinearPool
    perf_pool::LinearPool
end

"""
    IDEAScorecard

Complete panel calibration and performance-weighted IDEA aggregation summary produced by
[`score_idea_panel`](@ref) (Hemming et al. 2018, *PLOS ONE* 13(6):e0198468).

Implements `Tables.jl` row access over `expert_scores` and carries full [`CookeResult`](@ref)
diagnostics alongside per-target [`IDEATargetComparison`](@ref)s.
"""
struct IDEAScorecard
    workshop_title::String
    round::Union{Int, Symbol}
    target_confidence::Float64
    scale::Symbol
    distribution_family::Symbol
    n_seeds::Int
    n_targets::Int
    expert_scores::Vector{ExpertIDEAScore}
    target_comparisons::Vector{IDEATargetComparison}
    cooke_result::CookeResult
end

function _winkler_interval_score(low::Float64, high::Float64, y::Float64, alpha::Float64)
    pen = 0.0
    if y < low
        pen = (2.0 / alpha) * (low - y)
    elseif y > high
        pen = (2.0 / alpha) * (y - high)
    end
    return (high - low) + pen
end

function _strict_triple(
        low::Float64, best::Float64, high::Float64,
        lower_bound::Float64 = -Inf, upper_bound::Float64 = Inf
    )
    span = high - low
    eps_s = 1.0e-9 * max(span, 1.0e-6)
    l = (isfinite(lower_bound) && low <= lower_bound) ? low + eps_s : low
    h = (isfinite(upper_bound) && high >= upper_bound) ? high - eps_s : high
    if l >= h
        mid = 0.5 * (low + high)
        l = mid - 0.25 * span
        h = mid + 0.25 * span
    end
    b = (l < best < h) ? best : clamp(best, l + 1.0e-9 * (h - l), h - 1.0e-9 * (h - l))
    return l, b, h
end

function _fit_idea_target_dist(est::RescaledIDEAEstimate, family::Symbol)
    if family === :pert
        return fit_pert_quantiles(est; lambda = 4.0, center = :mode)
    elseif family === :metalog
        l, b, h = _strict_triple(est.low, est.best, est.high)
        lo = est.lower < l ? est.lower : -Inf
        hi = est.upper > h ? est.upper : Inf
        alpha = 0.5 * (1.0 - est.target_confidence)
        return fit_metalog(
            Float64[alpha, 0.5, 1.0 - alpha], Float64[l, b, h]; lower = lo,
            upper = hi, auto_feasible = true, expert = est.expert,
            variable = est.variable
        )
    elseif family === :splitnormal
        l, b, h = _strict_triple(est.low, est.best, est.high)
        return fit_split_normal(
            l, b, h; confidence = est.target_confidence,
            expert = est.expert, variable = est.variable
        )
    else
        throw(ArgumentError("distribution_family must be :pert, :metalog, or :splitnormal, got :$family"))
    end
end

"""
    score_idea_panel(ws::ElicitationWorkshop; round=:latest, target=nothing, scale=nothing,
                     trim_fraction=0.1, overshoot=0.10,
                     distribution_family=:pert) -> IDEAScorecard
    score_idea_panel(questions, responses; round=:latest, target=nothing, scale=nothing,
                     trim_fraction=0.1, overshoot=0.10,
                     distribution_family=:pert) -> IDEAScorecard

Evaluate expert calibration on seed questions (`is_seed == true && realization !== nothing`)
and compare equal-weighted vs Cooke performance-weighted IDEA aggregation on target
questions (`!is_seed`), following Hemming et al. (2018, *PLOS ONE* 13(6):e0198468).

For each expert, computes:
- Empirical interval coverage and calibration bias (`coverage - target_confidence`).
- Mean strictly proper Winkler / Gneiting–Raftery interval score
  `S_α(l, u; y) = (u - l) + (2/α)(l - y)1[y < l] + (2/α)(y - u)1[y > u]`.
- Mean absolute error (MAE) of `best` estimates.
- Cooke calibration score, seed information score, and normalised performance weights via
  [`cooke_classical_model`](@ref) on rescaled quantiles `[(1 - C)/2, 0.5, (1 + C)/2]`.

For each target question, compares equal-weighted mean, median, trimmed mean, and Cooke-IDEA
performance-weighted quantiles, and builds distribution-level `equal_pool` and `perf_pool`
([`LinearPool`](@ref)) fitted with `distribution_family` (`:pert`, `:metalog`, or
`:splitnormal`).
"""
function score_idea_panel(
        questions::AbstractVector{ElicitationQuestion},
        responses::AbstractVector{IDEAEstimate};
        round::Union{Integer, Symbol} = :latest,
        target::Union{Nothing, Real} = nothing,
        scale::Union{Nothing, Symbol} = nothing,
        trim_fraction::Real = 0.1,
        overshoot::Real = 0.1,
        distribution_family::Symbol = :pert,
        workshop_title::AbstractString = "IDEA Panel",
        expert_order::Union{Nothing, AbstractVector{Symbol}} = nothing
    )
    distribution_family in (:pert, :metalog, :splitnormal) ||
        throw(ArgumentError("distribution_family must be :pert, :metalog, or :splitnormal, got :$distribution_family"))
    tf = Float64(trim_fraction)
    (isfinite(tf) && 0.0 <= tf < 0.5) ||
        throw(ArgumentError("trim_fraction must lie in [0, 0.5), got $trim_fraction"))
    if scale !== nothing && !(scale in (:linear, :logit, :log_odds))
        throw(ArgumentError("scale must be nothing, :linear, or :logit, got :$scale"))
    end

    seed_qs = ElicitationQuestion[
        q
            for q in questions
            if q.is_seed && q.realization !== nothing
    ]
    isempty(seed_qs) &&
        throw(ArgumentError("score_idea_panel requires at least 1 seed question with is_seed=true and a finite realization"))
    target_qs = ElicitationQuestion[q for q in questions if !q.is_seed]

    filtered = _filter_responses(responses; round)
    isempty(filtered) &&
        throw(ArgumentError("no responses available for scoring in round $round"))

    # Determine participating experts in canonical order
    experts = Symbol[]
    seen_e = Set{Symbol}()
    if expert_order !== nothing
        present = Set{Symbol}(r.expert for r in filtered)
        for e in expert_order
            if e in present && !(e in seen_e)
                push!(experts, e)
                push!(seen_e, e)
            end
        end
    end
    for r in filtered
        if !(r.expert in seen_e)
            push!(experts, r.expert)
            push!(seen_e, r.expert)
        end
    end
    E = length(experts)

    # Index responses by (expert, variable)
    resp_map = Dict{Tuple{Symbol, Symbol}, IDEAEstimate}()
    for r in filtered
        resp_map[(r.expert, r.variable)] = r
    end

    # Verify every participating expert answered every seed question
    for e in experts, q in seed_qs
        haskey(resp_map, (e, q.id)) ||
            throw(ArgumentError("expert :$e is missing a response for seed question :$(q.id) in round $round"))
    end

    # Include target questions answered by all scored experts
    scored_targets = ElicitationQuestion[]
    for q in target_qs
        if all(e -> haskey(resp_map, (e, q.id)), experts)
            push!(scored_targets, q)
        end
    end

    common_target = target === nothing ? seed_qs[1].target_confidence : Float64(target)
    (isfinite(common_target) && 0.0 < common_target < 1.0) ||
        throw(ArgumentError("target confidence must lie strictly in (0, 1), got $common_target"))
    alpha = 1.0 - common_target
    probs = Float64[0.5 * alpha, 0.5, 1.0 - 0.5 * alpha]

    M = length(seed_qs)
    T = length(scored_targets)
    seed_rescaled = Matrix{RescaledIDEAEstimate}(undef, E, M)
    target_rescaled = Matrix{RescaledIDEAEstimate}(undef, E, T)
    assessments = ExpertAssessment[]
    sizehint!(assessments, E)

    for (ei, e) in enumerate(experts)
        sq_mat = Matrix{Float64}(undef, M, 3)
        for (mi, q) in enumerate(seed_qs)
            r_raw = resp_map[(e, q.id)]
            r_norm = _validate_and_normalize_response(q, r_raw)
            sc_q = scale === nothing ? q.scale : scale
            resc = idea_four_step_rescale(r_norm; target = common_target, scale = sc_q)
            seed_rescaled[ei, mi] = resc
            l_s, b_s, h_s = _strict_triple(resc.low, resc.best, resc.high, q.lower, q.upper)
            sq_mat[mi, 1] = l_s
            sq_mat[mi, 2] = b_s
            sq_mat[mi, 3] = h_s
        end
        tq_mat = Matrix{Float64}(undef, T, 3)
        for (ti, q) in enumerate(scored_targets)
            r_raw = resp_map[(e, q.id)]
            r_norm = _validate_and_normalize_response(q, r_raw)
            sc_q = scale === nothing ? q.scale : scale
            resc = idea_four_step_rescale(r_norm; target = common_target, scale = sc_q)
            target_rescaled[ei, ti] = resc
            l_s, b_s, h_s = _strict_triple(resc.low, resc.best, resc.high, q.lower, q.upper)
            tq_mat[ti, 1] = l_s
            tq_mat[ti, 2] = b_s
            tq_mat[ti, 3] = h_s
        end
        push!(assessments, ExpertAssessment(e, sq_mat, tq_mat; probs))
    end

    cooke_seeds = SeedQuestion[]
    sizehint!(cooke_seeds, M)
    for q in seed_qs
        y = q.realization
        y === nothing &&
            throw(ArgumentError("seed question :$(q.id) is missing a finite realization"))
        push!(
            cooke_seeds,
            SeedQuestion(q.id, y; support_low = q.lower, support_high = q.upper)
        )
    end
    cooke_targets = TargetQuestion[
        TargetQuestion(
            q.id; support_low = q.lower,
            support_high = q.upper
        )
            for q in scored_targets
    ]
    cooke_res = cooke_classical_model(
        cooke_seeds, assessments; targets = cooke_targets,
        overshoot
    )

    # Per-expert calibration, Winkler interval score, MAE, and Cooke weights
    expert_scores = ExpertIDEAScore[]
    sizehint!(expert_scores, E)
    for (ei, e) in enumerate(experts)
        covered = 0
        winkler_sum = 0.0
        ae_sum = 0.0
        for (mi, q) in enumerate(seed_qs)
            resc = seed_rescaled[ei, mi]
            y = q.realization::Float64
            if resc.low <= y <= resc.high
                covered += 1
            end
            winkler_sum += _winkler_interval_score(resc.low, resc.high, y, alpha)
            ae_sum += abs(resc.best - y)
        end
        cov = covered / M
        push!(
            expert_scores,
            ExpertIDEAScore(
                e, M, cov, cov - common_target, winkler_sum / M, ae_sum / M,
                cooke_res.calibration[ei], cooke_res.information_seed[ei],
                cooke_res.global_weights[ei], cooke_res.equal_weights[ei]
            )
        )
    end

    # Per-target comparisons & fitted LinearPools
    comparisons = IDEATargetComparison[]
    sizehint!(comparisons, T)
    for (ti, q) in enumerate(scored_targets)
        rescs_t = RescaledIDEAEstimate[target_rescaled[ei, ti] for ei in 1:E]
        lows = Float64[r.low for r in rescs_t]
        bests = Float64[r.best for r in rescs_t]
        highs = Float64[r.high for r in rescs_t]
        fits = [_fit_idea_target_dist(r, distribution_family) for r in rescs_t]
        eq_pool = LinearPool(fits, cooke_res.equal_weights; expert_names = experts)
        pw_pool = LinearPool(fits, cooke_res.global_weights; expert_names = experts)
        push!(
            comparisons,
            IDEATargetComparison(
                q.id, q.prompt, common_target, rescs_t[1].scale,
                distribution_family, mean(lows), mean(bests),
                mean(highs), median(lows), median(bests), median(highs),
                _trimmed_mean(lows, tf), _trimmed_mean(bests, tf),
                _trimmed_mean(highs, tf),
                cooke_res.dm_target_quantiles[ti, 1],
                cooke_res.dm_target_quantiles[ti, 2],
                cooke_res.dm_target_quantiles[ti, 3], eq_pool, pw_pool
            )
        )
    end

    out_scale = if scale !== nothing
        scale === :log_odds ? :logit : scale
    else
        all_scales = unique(q.scale for q in vcat(seed_qs, scored_targets))
        length(all_scales) == 1 ? all_scales[1] : :mixed
    end

    return IDEAScorecard(
        String(workshop_title), round, common_target, out_scale,
        distribution_family, M, T, expert_scores, comparisons, cooke_res
    )
end

function score_idea_panel(
        ws::ElicitationWorkshop;
        round::Union{Integer, Symbol} = :latest,
        target::Union{Nothing, Real} = nothing,
        scale::Union{Nothing, Symbol} = nothing,
        trim_fraction::Real = 0.1,
        overshoot::Real = 0.1,
        distribution_family::Symbol = :pert
    )
    exp_order = Symbol[e.id for e in ws.experts]
    return score_idea_panel(
        ws.questions, ws.responses; round, target, scale, trim_fraction,
        overshoot, distribution_family, workshop_title = ws.title,
        expert_order = exp_order
    )
end

# ==============================================================================
# 5. IDEA Round 1 -> Round 2 Behavioral Convergence & Herding Diagnostics
# ==============================================================================

"""
    QuestionRoundDiagnostic

Per-question Round 1 → Round 2 behavioral convergence and herding diagnostic inside an
[`IDEARoundDiagnostics`](@ref) audit produced by [`idea_round_diagnostics`](@ref).

Fields:
- `question_id::Symbol`: question identifier.
- `is_seed::Bool`: `true` when a finite ground-truth realization is available for scoring.
- `realization::Union{Nothing, Float64}`: known ground truth, if available.
- `n_experts::Int`: number of experts with paired Round 1 and Round 2 responses.
- `target_confidence::Float64`: common rescaled credible-interval level.
- `r1_width::Float64`, `r2_width::Float64`: mean rescaled interval widths in Rounds 1 and 2.
- `width_ratio::Float64`: `r2_width / r1_width`.
- `width_compression::Float64`: fractional interval collapse `1 - r2_width / r1_width`.
- `r1_median::Float64`, `r2_median::Float64`, `median_shift::Float64`: group median best
  estimates and shift `r2_median - r1_median`.
- `r1_iqr::Float64`, `r2_iqr::Float64`, `iqr_ratio::Float64`, `iqr_narrowing::Float64`:
  inter-expert IQR of best estimates in Rounds 1 and 2, their ratio, and fractional narrowing.
- `r1_coverage`, `r2_coverage`, `delta_coverage`: empirical seed coverage (`r2 - r1`,
  `nothing` on target questions without truth).
- `r1_winkler`, `r2_winkler`, `delta_winkler`: mean strictly proper Winkler interval score
  (`r2 - r1`, where negative values indicate improvement; `nothing` without truth).
- `outlier_anchor_flagged::Bool`: `true` when non-outlier experts converged sharply toward
  an extreme Round 1 outlier without reciprocal revision by that outlier.
- `outlier_anchor_expert::Union{Nothing, Symbol}`: identifier of the anchoring Round 1
  outlier, if detected.
- `herding_flagged::Bool`: `true` when sharp interval collapse occurred without empirical
  calibration/Winkler improvement or when outlier anchoring was detected.
- `herding_reasons::Vector{Symbol}`: diagnostic reason codes (`:sharp_interval_collapse`,
  `:calibration_degradation`, `:outlier_anchoring`).
"""
struct QuestionRoundDiagnostic
    question_id::Symbol
    is_seed::Bool
    realization::Union{Nothing, Float64}
    n_experts::Int
    target_confidence::Float64
    r1_width::Float64
    r2_width::Float64
    width_ratio::Float64
    width_compression::Float64
    r1_median::Float64
    r2_median::Float64
    median_shift::Float64
    r1_iqr::Float64
    r2_iqr::Float64
    iqr_ratio::Float64
    iqr_narrowing::Float64
    r1_coverage::Union{Nothing, Float64}
    r2_coverage::Union{Nothing, Float64}
    delta_coverage::Union{Nothing, Float64}
    r1_winkler::Union{Nothing, Float64}
    r2_winkler::Union{Nothing, Float64}
    delta_winkler::Union{Nothing, Float64}
    outlier_anchor_flagged::Bool
    outlier_anchor_expert::Union{Nothing, Symbol}
    herding_flagged::Bool
    herding_reasons::Vector{Symbol}
end

"""
    IDEARoundDiagnostics

Panel-level and per-question Round 1 → Round 2 behavioral convergence and herding audit
produced by [`idea_round_diagnostics`](@ref).

Quantifies interval width ratios (`r2_width / r1_width`), median shifts, inter-expert IQR
narrowing, seed-question empirical coverage and Winkler-score deltas (`delta_coverage`,
`delta_winkler`), and potential **herding / anchoring** (`herding_flagged::Bool`). Implements
`Tables.jl` row access over `questions`.
"""
struct IDEARoundDiagnostics
    workshop_title::String
    round1::Int
    round2::Int
    herding_compression_threshold::Float64
    n_questions::Int
    n_seed_questions::Int
    questions::Vector{QuestionRoundDiagnostic}
    mean_width_ratio::Float64
    mean_width_compression::Float64
    mean_abs_median_shift::Float64
    mean_iqr_narrowing::Float64
    panel_r1_coverage::Union{Nothing, Float64}
    panel_r2_coverage::Union{Nothing, Float64}
    delta_coverage::Union{Nothing, Float64}
    panel_r1_winkler::Union{Nothing, Float64}
    panel_r2_winkler::Union{Nothing, Float64}
    delta_winkler::Union{Nothing, Float64}
    n_flagged::Int
    flagged_questions::Vector{Symbol}
    herding_flagged::Bool
end

function _normalize_seed_truths(ws::ElicitationWorkshop, seed_truths)
    known = Dict{Symbol, ElicitationQuestion}(q.id => q for q in ws.questions)
    truths = Dict{Symbol, Float64}()
    for q in ws.questions
        if q.realization !== nothing
            truths[q.id] = q.realization
        end
    end
    seed_truths === nothing && return truths

    entries = if seed_truths isa AbstractDict
        [(Symbol(k), v) for (k, v) in pairs(seed_truths)]
    elseif seed_truths isa NamedTuple
        [(Symbol(k), v) for (k, v) in pairs(seed_truths)]
    elseif seed_truths isa AbstractVector{<:Pair}
        [(Symbol(first(p)), last(p)) for p in seed_truths]
    else
        throw(ArgumentError("seed_truths must be nothing, a Dict, NamedTuple, or Vector of Pairs, got $(typeof(seed_truths))"))
    end

    for (qid, raw_v) in entries
        haskey(known, qid) ||
            throw(ArgumentError("unknown question :$qid in seed_truths"))
        q = known[qid]
        val = Float64(raw_v)
        isfinite(val) ||
            throw(ArgumentError("seed truth for :$qid must be finite, got $raw_v"))
        (q.lower <= val <= q.upper) ||
            throw(
            QuantileOrderError(
                :realization, [q.lower, val, q.upper],
                "seed truth $val for :$qid lies outside question bounds [$(q.lower), $(q.upper)]"
            )
        )
        truths[qid] = val
    end
    return truths
end

function _detect_outlier_anchoring(
        experts::Vector{Symbol},
        r1_bests::Vector{Float64},
        r2_bests::Vector{Float64},
        r1_med::Float64,
        r2_med::Float64,
        thresh::Float64
    )
    n = length(r1_bests)
    n < 3 && return false, nothing

    best_idx = 1
    best_dev = abs(r1_bests[1] - r1_med)
    for i in 2:n
        dev = abs(r1_bests[i] - r1_med)
        if dev > best_dev
            best_dev = dev
            best_idx = i
        end
    end
    best_dev <= 0.0 && return false, nothing

    tukey = _iqr_outlier_flags(r1_bests)
    others_r1 = Vector{Float64}(undef, n - 1)
    k_other = 0
    for j in 1:n
        j == best_idx && continue
        k_other += 1
        others_r1[k_other] = r1_bests[j]
    end
    others_span = maximum(others_r1) - minimum(others_r1)
    others_med = median(others_r1)
    is_detached = abs(r1_bests[best_idx] - others_med) > 2.5 * max(others_span, 1.0e-12)
    (tukey[best_idx] || is_detached) || return false, nothing

    anchor = r1_bests[best_idx]
    d1_sum = 0.0
    d2_sum = 0.0
    move_sum = 0.0
    for j in 1:n
        j == best_idx && continue
        d1_sum += abs(r1_bests[j] - anchor)
        d2_sum += abs(r2_bests[j] - anchor)
        move_sum += abs(r2_bests[j] - r1_bests[j])
    end
    m_other = n - 1
    d1_others = d1_sum / m_other
    d2_others = d2_sum / m_other
    others_move = move_sum / m_other
    anchor_move = abs(r2_bests[best_idx] - anchor)

    shift_frac = d1_others > 0.0 ? (d1_others - d2_others) / d1_others : 0.0
    med_toward_anchor = (r2_med - r1_med) * (anchor - r1_med) > 0.0
    anchor_stubborn = (anchor_move < 0.5 * others_move) || (anchor_move <= 0.1 * d1_others)

    if shift_frac >= thresh && med_toward_anchor && anchor_stubborn
        return true, experts[best_idx]
    end
    return false, nothing
end

"""
    idea_round_diagnostics(ws::ElicitationWorkshop; seed_truths=nothing,
                           herding_compression_threshold=0.35, round1=1, round2=2,
                           target=nothing, scale=nothing) -> IDEARoundDiagnostics

Audit Round 1 → Round 2 behavioral convergence and screen for group **herding / anchoring**
across all questions in `ws` with paired responses in `round1` and `round2`.

- Computes per-question and panel-level interval width ratio (`r2_width / r1_width`),
  fractional width compression (`1 - r2_width / r1_width`), median shift, inter-expert IQR
  narrowing, and—on seed questions (from `q.realization` or overridden via `seed_truths`)—
  empirical coverage and Winkler interval-score deltas (`delta_coverage`, `delta_winkler`).
- Flags potential **herding / anchoring** (`herding_flagged = true`) whenever:
  1. Group credible intervals collapse by at least `herding_compression_threshold` (default
     `0.35`, i.e., `r2_width / r1_width <= 0.65`) without improving empirical coverage or
     Winkler interval score; or
  2. Non-outlier experts converge sharply in Round 2 toward an extreme Round 1 outlier while
     that outlier moves little in return (`outlier_anchor_flagged = true`).
"""
function idea_round_diagnostics(
        ws::ElicitationWorkshop;
        seed_truths::Union{Nothing, AbstractDict, NamedTuple, AbstractVector{<:Pair}} = nothing,
        herding_compression_threshold::Real = 0.35,
        round1::Integer = 1,
        round2::Integer = 2,
        target::Union{Nothing, Real} = nothing,
        scale::Union{Nothing, Symbol} = nothing
    )
    thresh = Float64(herding_compression_threshold)
    (isfinite(thresh) && 0.0 < thresh < 1.0) ||
        throw(ArgumentError("herding_compression_threshold must lie strictly in (0, 1), got $herding_compression_threshold"))
    r1_num = Int(round1)
    r2_num = Int(round2)
    (r1_num >= 1 && r2_num >= 1 && r1_num != r2_num) ||
        throw(ArgumentError("round1 ($round1) and round2 ($round2) must be distinct integers >= 1"))
    if target !== nothing
        tf = Float64(target)
        (isfinite(tf) && 0.0 < tf < 1.0) ||
            throw(ArgumentError("target must lie strictly in (0, 1), got $target"))
    end
    if scale !== nothing && !(scale in (:linear, :logit, :log_odds))
        throw(ArgumentError("scale must be nothing, :linear, or :logit, got :$scale"))
    end

    truth_map = _normalize_seed_truths(ws, seed_truths)
    exp_order = Dict{Symbol, Int}(e.id => i for (i, e) in enumerate(ws.experts))

    # Index responses by (question_id, round) -> Dict{expert => IDEAEstimate}
    r1_by_q = Dict{Symbol, Dict{Symbol, IDEAEstimate}}()
    r2_by_q = Dict{Symbol, Dict{Symbol, IDEAEstimate}}()
    for r in ws.responses
        if r.round == r1_num
            d = get!(r1_by_q, r.variable) do
                return Dict{Symbol, IDEAEstimate}()
            end
            d[r.expert] = r
        elseif r.round == r2_num
            d = get!(r2_by_q, r.variable) do
                return Dict{Symbol, IDEAEstimate}()
            end
            d[r.expert] = r
        end
    end

    # Pass 1: compute raw per-question metrics
    raw_items = Vector{
        @NamedTuple{
            qid::Symbol,
            truth::Union{Nothing, Float64},
            n::Int,
            tgt::Float64,
            r1_w::Float64,
            r2_w::Float64,
            w_ratio::Float64,
            w_comp::Float64,
            r1_med::Float64,
            r2_med::Float64,
            med_shift::Float64,
            r1_iqr::Float64,
            r2_iqr::Float64,
            iqr_ratio::Float64,
            iqr_nar::Float64,
            r1_cov::Union{Nothing, Float64},
            r2_cov::Union{Nothing, Float64},
            d_cov::Union{Nothing, Float64},
            r1_wink::Union{Nothing, Float64},
            r2_wink::Union{Nothing, Float64},
            d_wink::Union{Nothing, Float64},
            anchor_flag::Bool,
            anchor_exp::Union{Nothing, Symbol},
        }
    }()

    for q in ws.questions
        d1 = get(r1_by_q, q.id, nothing)
        d2 = get(r2_by_q, q.id, nothing)
        (d1 === nothing || d2 === nothing) && continue

        paired_exps = Symbol[e for e in keys(d1) if haskey(d2, e)]
        isempty(paired_exps) && continue
        sort!(paired_exps; by = e -> get(exp_order, e, typemax(Int)))

        tgt = target === nothing ? q.target_confidence : Float64(target)
        sc = scale === nothing ? q.scale : scale
        n = length(paired_exps)

        r1_rescs = Vector{RescaledIDEAEstimate}(undef, n)
        r2_rescs = Vector{RescaledIDEAEstimate}(undef, n)
        r1_widths = Vector{Float64}(undef, n)
        r2_widths = Vector{Float64}(undef, n)
        r1_bests = Vector{Float64}(undef, n)
        r2_bests = Vector{Float64}(undef, n)

        for i in 1:n
            e = paired_exps[i]
            e1 = idea_four_step_rescale(d1[e]; target = tgt, scale = sc)
            e2 = idea_four_step_rescale(d2[e]; target = tgt, scale = sc)
            r1_rescs[i] = e1
            r2_rescs[i] = e2
            r1_widths[i] = e1.high - e1.low
            r2_widths[i] = e2.high - e2.low
            r1_bests[i] = e1.best
            r2_bests[i] = e2.best
        end

        r1_w = mean(r1_widths)
        r2_w = mean(r2_widths)
        w_ratio = r1_w > 0.0 ? r2_w / r1_w : 1.0
        w_comp = 1.0 - w_ratio

        r1_med = median(r1_bests)
        r2_med = median(r2_bests)
        med_shift = r2_med - r1_med

        r1_iqr = n >= 2 ?
            Float64(Statistics.quantile(r1_bests, 0.75)) -
            Float64(Statistics.quantile(r1_bests, 0.25)) : 0.0
        r2_iqr = n >= 2 ?
            Float64(Statistics.quantile(r2_bests, 0.75)) -
            Float64(Statistics.quantile(r2_bests, 0.25)) : 0.0
        iqr_ratio = r1_iqr > 0.0 ? r2_iqr / r1_iqr : (r2_iqr == 0.0 ? 1.0 : Inf)
        iqr_nar = r1_iqr > 0.0 ? (r1_iqr - r2_iqr) / r1_iqr : 0.0

        truth = get(truth_map, q.id, nothing)
        r1_cov = nothing
        r2_cov = nothing
        d_cov = nothing
        r1_wink = nothing
        r2_wink = nothing
        d_wink = nothing
        if truth !== nothing
            alpha = 1.0 - tgt
            c1 = 0
            c2 = 0
            w1_sum = 0.0
            w2_sum = 0.0
            for i in 1:n
                e1 = r1_rescs[i]
                e2 = r2_rescs[i]
                (e1.low <= truth <= e1.high) && (c1 += 1)
                (e2.low <= truth <= e2.high) && (c2 += 1)
                w1_sum += _winkler_interval_score(e1.low, e1.high, truth, alpha)
                w2_sum += _winkler_interval_score(e2.low, e2.high, truth, alpha)
            end
            r1_cov = c1 / n
            r2_cov = c2 / n
            d_cov = r2_cov - r1_cov
            r1_wink = w1_sum / n
            r2_wink = w2_sum / n
            d_wink = r2_wink - r1_wink
        end

        anchor_flag, anchor_exp = _detect_outlier_anchoring(
            paired_exps, r1_bests, r2_bests, r1_med, r2_med, thresh
        )

        push!(
            raw_items,
            (;
                qid = q.id, truth, n, tgt, r1_w, r2_w, w_ratio, w_comp,
                r1_med, r2_med, med_shift, r1_iqr, r2_iqr, iqr_ratio, iqr_nar,
                r1_cov, r2_cov, d_cov, r1_wink, r2_wink, d_wink,
                anchor_flag, anchor_exp,
            )
        )
    end

    isempty(raw_items) &&
        throw(ArgumentError("no questions in workshop \"$(ws.title)\" have paired responses in rounds $r1_num and $r2_num"))

    # Panel-level seed calibration & Winkler deltas
    seed_r1_covs = Float64[]
    seed_r2_covs = Float64[]
    seed_r1_winks = Float64[]
    seed_r2_winks = Float64[]
    for item in raw_items
        if item.truth !== nothing
            push!(seed_r1_covs, item.r1_cov::Float64)
            push!(seed_r2_covs, item.r2_cov::Float64)
            push!(seed_r1_winks, item.r1_wink::Float64)
            push!(seed_r2_winks, item.r2_wink::Float64)
        end
    end

    n_seeds = length(seed_r1_covs)
    panel_r1_cov = n_seeds > 0 ? mean(seed_r1_covs) : nothing
    panel_r2_cov = n_seeds > 0 ? mean(seed_r2_covs) : nothing
    panel_d_cov = n_seeds > 0 ? (panel_r2_cov::Float64 - panel_r1_cov::Float64) : nothing
    panel_r1_wink = n_seeds > 0 ? mean(seed_r1_winks) : nothing
    panel_r2_wink = n_seeds > 0 ? mean(seed_r2_winks) : nothing
    panel_d_wink = n_seeds > 0 ? (panel_r2_wink::Float64 - panel_r1_wink::Float64) : nothing

    panel_seed_improved = if panel_d_cov !== nothing && panel_d_wink !== nothing
        (panel_d_cov > 0.0 && panel_d_wink <= 0.0) ||
            (panel_d_cov >= 0.0 && panel_d_wink < -1.0e-12)
    else
        false
    end

    # Pass 2: build per-question QuestionRoundDiagnostic with herding flags
    q_diags = Vector{QuestionRoundDiagnostic}(undef, length(raw_items))
    flagged_qs = Symbol[]
    sum_w_ratio = 0.0
    sum_w_comp = 0.0
    sum_abs_shift = 0.0
    sum_iqr_nar = 0.0

    for (idx, item) in enumerate(raw_items)
        reasons = Symbol[]
        sharp_collapse = item.w_comp >= thresh
        if item.truth !== nothing
            dc = item.d_cov::Float64
            dw = item.d_wink::Float64
            not_improved = (dc < 0.0) || (dw >= 0.0 && dc <= 0.0)
            if sharp_collapse && not_improved
                push!(reasons, :sharp_interval_collapse)
                if dc < 0.0 || dw > 0.0
                    push!(reasons, :calibration_degradation)
                end
            end
        else
            if sharp_collapse && !panel_seed_improved
                push!(reasons, :sharp_interval_collapse)
            end
        end
        if item.anchor_flag
            push!(reasons, :outlier_anchoring)
        end
        is_flagged = !isempty(reasons)
        is_flagged && push!(flagged_qs, item.qid)

        sum_w_ratio += item.w_ratio
        sum_w_comp += item.w_comp
        sum_abs_shift += abs(item.med_shift)
        sum_iqr_nar += item.iqr_nar

        q_diags[idx] = QuestionRoundDiagnostic(
            item.qid, item.truth !== nothing, item.truth, item.n, item.tgt,
            item.r1_w, item.r2_w, item.w_ratio, item.w_comp,
            item.r1_med, item.r2_med, item.med_shift,
            item.r1_iqr, item.r2_iqr, item.iqr_ratio, item.iqr_nar,
            item.r1_cov, item.r2_cov, item.d_cov,
            item.r1_wink, item.r2_wink, item.d_wink,
            item.anchor_flag, item.anchor_exp, is_flagged, reasons
        )
    end

    nq = length(q_diags)
    mean_w_ratio = sum_w_ratio / nq
    mean_w_comp = sum_w_comp / nq
    mean_abs_shift = sum_abs_shift / nq
    mean_iqr_nar = sum_iqr_nar / nq

    panel_herding = !isempty(flagged_qs) ||
        (mean_w_comp >= thresh && !panel_seed_improved)

    return IDEARoundDiagnostics(
        ws.title, r1_num, r2_num, thresh, nq, n_seeds, q_diags,
        mean_w_ratio, mean_w_comp, mean_abs_shift, mean_iqr_nar,
        panel_r1_cov, panel_r2_cov, panel_d_cov,
        panel_r1_wink, panel_r2_wink, panel_d_wink,
        length(flagged_qs), flagged_qs, panel_herding
    )
end
