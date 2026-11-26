pub fn bash_init(bin_path: &str, model_path: &str, feedback_path: &str) -> String {
    format!(
        r#"# nxt-client Bash integration (sub-ms daemon + live inline typeahead + closed-loop feedback)
export NXT_CLIENT_BIN="{bin_path}"
export NXT_MODEL_PATH="${{NXT_MODEL_PATH:-{model_path}}}"
export NXT_FEEDBACK_PATH="${{NXT_FEEDBACK_PATH:-{feedback_path}}}"

__nxt_prev1=""
__nxt_prev2=""
__nxt_last_exit=0
__nxt_last_hist_num=""
__nxt_last_suggestion=""

# Start background daemon once for <0.2ms predictions & in-memory updates
if [[ -z "${{NXT_NO_DAEMON:-}}" ]]; then
    ("$NXT_CLIENT_BIN" daemon --model "$NXT_MODEL_PATH" --feedback "$NXT_FEEDBACK_PATH" >/dev/null 2>&1 &)
fi

__nxt_prompt_hook() {{
    local exit_code=$?
    local hist_line hist_num cmd
    hist_line="$(HISTTIMEFORMAT='' builtin history 1 2>/dev/null)"
    read -r hist_num cmd <<<"$hist_line"

    if [[ -n "$cmd" && "$hist_num" != "$__nxt_last_hist_num" ]]; then
        __nxt_last_hist_num="$hist_num"
        local sugg="$__nxt_last_suggestion"
        __nxt_last_suggestion=""
        # Async closed-loop update (boosts accepted/corrected commands, penalizes rejected)
        ("$NXT_CLIENT_BIN" record \
            --model "$NXT_MODEL_PATH" \
            --feedback "$NXT_FEEDBACK_PATH" \
            --cmd "$cmd" \
            --cwd "$PWD" \
            --prev "$__nxt_prev1" \
            --prev2 "$__nxt_prev2" \
            --exit "$__nxt_last_exit" \
            --suggested "$sugg" >/dev/null 2>&1 &)
        __nxt_prev2="$__nxt_prev1"
        __nxt_prev1="$cmd"
    fi
    __nxt_last_exit=$exit_code
}}

if [[ ";${{PROMPT_COMMAND}};" != *";__nxt_prompt_hook;"* ]]; then
    PROMPT_COMMAND="__nxt_prompt_hook${{PROMPT_COMMAND:+;$PROMPT_COMMAND}}"
fi

# Live inline typeahead drawer with dimmed ghost text + top-5 candidates
__nxt_typeahead_widget() {{
    local chosen
    chosen="$("$NXT_CLIENT_BIN" typeahead \
        --model "$NXT_MODEL_PATH" \
        --cwd "$PWD" \
        --prev "$__nxt_prev1" \
        --prev2 "$__nxt_prev2" \
        --exit "$__nxt_last_exit" \
        --prefix "$READLINE_LINE" 2>/dev/null)"
    if [[ -n "$chosen" ]]; then
        if [[ "$chosen" != "$READLINE_LINE" ]]; then
            __nxt_last_suggestion="$chosen"
        fi
        READLINE_LINE="$chosen"
        READLINE_POINT=${{#READLINE_LINE}}
    fi
}}

# Press Ctrl+G to open live inline top-5 typeahead drawer
bind -x '"\C-g": __nxt_typeahead_widget'

# Always-on dimmed inline ghost text when ble.sh (Bash Line Editor) is loaded
if [[ -n "${{BLE_VERSION:-}}" ]]; then
    # Disable ble.sh's heavy pure-Bash per-keystroke syntax & filesystem highlighting
    bleopt highlight_syntax=
    bleopt highlight_filename=
    bleopt highlight_variable=

    __nxt_setup_blesh() {{
        bleopt complete_auto_complete=1
        bleopt complete_auto_delay=80
        bleopt complete_auto_menu=
        bleopt complete_auto_complete_opts=syntax-disabled:history-disabled
        ble-face -s auto_complete fg=242

        ble/complete/auto-complete/source:nxt() {{
            ((_ble_edit_ind == ${{#_ble_edit_str}})) || return 1
            local command
            command="$("$NXT_CLIENT_BIN" predict \
                --model "$NXT_MODEL_PATH" \
                --cwd "$PWD" \
                --prev "$__nxt_prev1" \
                --prev2 "$__nxt_prev2" \
                --exit "$__nxt_last_exit" \
                --prefix "$_ble_edit_str" \
                --best 2>/dev/null)"
            [[ -n $command && $command == "$_ble_edit_str"* && $command != "$_ble_edit_str" ]] || return 1
            __nxt_last_suggestion="$command"
            ble/complete/auto-complete/enter h 0 "${{command:${{#_ble_edit_str}}}}" '' "$command"
        }}

        # Only use our sub-ms Rust nxt daemon for live ghost text (no slow pure-Bash syntax fallback)
        _ble_complete_auto_source=(nxt)
    }}
    blehook/eval-after-load complete __nxt_setup_blesh
fi

nxt-suggest() {{
    "$NXT_CLIENT_BIN" predict \
        --model "$NXT_MODEL_PATH" \
        --cwd "$PWD" \
        --prev "$__nxt_prev1" \
        --prev2 "$__nxt_prev2" \
        --exit "$__nxt_last_exit" \
        --prefix "$*" \
        --k 5 \
        --scores
}}
"#
    )
}

pub fn fish_init(bin_path: &str, model_path: &str, feedback_path: &str) -> String {
    format!(
        r#"# nxt-client Fish integration (sub-ms daemon + live inline typeahead + closed-loop feedback)
set -gx NXT_CLIENT_BIN "{bin_path}"
if not set -q NXT_MODEL_PATH
    set -gx NXT_MODEL_PATH "{model_path}"
end
if not set -q NXT_FEEDBACK_PATH
    set -gx NXT_FEEDBACK_PATH "{feedback_path}"
end

if not set -q NXT_NO_DAEMON
    $NXT_CLIENT_BIN daemon --model "$NXT_MODEL_PATH" --feedback "$NXT_FEEDBACK_PATH" >/dev/null 2>&1 &
end

set -g __nxt_prev1 ""
set -g __nxt_prev2 ""
set -g __nxt_last_exit 0
set -g __nxt_last_suggestion ""

function __nxt_postexec --on-event fish_postexec
    set -l exit_code $status
    set -l cmd $argv[1]
    if test -n "$cmd"
        set -l sugg "$__nxt_last_suggestion"
        set -g __nxt_last_suggestion ""
        $NXT_CLIENT_BIN record \
            --model "$NXT_MODEL_PATH" \
            --feedback "$NXT_FEEDBACK_PATH" \
            --cmd "$cmd" \
            --cwd "$PWD" \
            --prev "$__nxt_prev1" \
            --prev2 "$__nxt_prev2" \
            --exit "$__nxt_last_exit" \
            --suggested "$sugg" >/dev/null 2>&1 &
        set -g __nxt_prev2 "$__nxt_prev1"
        set -g __nxt_prev1 "$cmd"
    end
    set -g __nxt_last_exit $exit_code
end

function __nxt_typeahead_widget
    set -l buf (commandline)
    set -l chosen ($NXT_CLIENT_BIN typeahead \
        --model "$NXT_MODEL_PATH" \
        --cwd "$PWD" \
        --prev "$__nxt_prev1" \
        --prev2 "$__nxt_prev2" \
        --exit "$__nxt_last_exit" \
        --prefix "$buf" 2>/dev/null)
    if test -n "$chosen"
        if test "$chosen" != "$buf"
            set -g __nxt_last_suggestion "$chosen"
        end
        commandline -r "$chosen"
        commandline -f end-of-line
    end
end

bind \cg __nxt_typeahead_widget
"#
    )
}

pub fn zsh_init(bin_path: &str, model_path: &str, feedback_path: &str) -> String {
    format!(
        r#"# nxt-client Zsh integration (always-on dimmed ghost text via daemon + closed-loop feedback)
export NXT_CLIENT_BIN="{bin_path}"
export NXT_MODEL_PATH="${{NXT_MODEL_PATH:-{model_path}}}"
export NXT_FEEDBACK_PATH="${{NXT_FEEDBACK_PATH:-{feedback_path}}}"

if [[ -z "${{NXT_NO_DAEMON:-}}" ]]; then
    ("$NXT_CLIENT_BIN" daemon --model "$NXT_MODEL_PATH" --feedback "$NXT_FEEDBACK_PATH" >/dev/null 2>&1 &)
fi

__nxt_prev1=""
__nxt_prev2=""
__nxt_last_exit=0
__nxt_current_cmd=""
__nxt_last_suggestion=""

__nxt_preexec() {{
    __nxt_current_cmd="$1"
    POSTDISPLAY=""
}}

__nxt_precmd() {{
    local exit_code=$?
    if [[ -n "$__nxt_current_cmd" ]]; then
        local sugg="$__nxt_last_suggestion"
        __nxt_last_suggestion=""
        ("$NXT_CLIENT_BIN" record \
            --model "$NXT_MODEL_PATH" \
            --feedback "$NXT_FEEDBACK_PATH" \
            --cmd "$__nxt_current_cmd" \
            --cwd "$PWD" \
            --prev "$__nxt_prev1" \
            --prev2 "$__nxt_prev2" \
            --exit "$__nxt_last_exit" \
            --suggested "$sugg" >/dev/null 2>&1 &)
        __nxt_prev2="$__nxt_prev1"
        __nxt_prev1="$__nxt_current_cmd"
        __nxt_current_cmd=""
    fi
    __nxt_last_exit=$exit_code
}}

autoload -Uz add-zsh-hook
add-zsh-hook preexec __nxt_preexec
add-zsh-hook precmd __nxt_precmd

# Always-on live ghost text on every keystroke using POSTDISPLAY
__nxt_update_ghost() {{
    local suggestion
    suggestion="$("$NXT_CLIENT_BIN" predict \
        --model "$NXT_MODEL_PATH" \
        --cwd "$PWD" \
        --prev "$__nxt_prev1" \
        --prev2 "$__nxt_prev2" \
        --exit "$__nxt_last_exit" \
        --prefix "$BUFFER" \
        --best 2>/dev/null)"
    if [[ -n "$suggestion" && "$suggestion" == "$BUFFER"* && "$suggestion" != "$BUFFER" ]]; then
        POSTDISPLAY="${{suggestion#$BUFFER}}"
        region_highlight=("${{#BUFFER}} $(( ${{#BUFFER}} + ${{#POSTDISPLAY}} )) fg=8")
        __nxt_last_suggestion="$suggestion"
    else
        POSTDISPLAY=""
    fi
}}

__nxt_accept_ghost() {{
    if [[ -n "$POSTDISPLAY" ]]; then
        BUFFER="${{BUFFER}}${{POSTDISPLAY}}"
        CURSOR=${{#BUFFER}}
        POSTDISPLAY=""
    fi
}}

zle -N __nxt_accept_ghost
zle -N zle-line-pre-redraw __nxt_update_ghost
bindkey '^G' __nxt_accept_ghost
"#
    )
}
