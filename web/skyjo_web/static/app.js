'use strict';

const screen = document.querySelector('#screen');
const notice = document.querySelector('#notice');
const route = location.pathname.replace(/\/$/, '') || '/';
const inviteKey = 'skyjo.pending-invite';
const FLIP_START = 4;
const REPLACE_START = 16;
let me;
let game;
let keepDraw = false;
let lastPlay = null;
let busy = false;
let invite = '';
let busyTimer;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function box(tag, className, ...children) {
  const node = el(tag, className);
  node.append(...children.filter(node => node != null));
  return node;
}

function button(label, onClick, className = 'action') {
  const node = el('button', className, label);
  node.type = 'button';
  node.addEventListener('click', onClick);
  return node;
}

function link(label, href, className = 'button-link') {
  const node = el('a', className, label);
  node.href = href;
  return node;
}

function field(label, type, name, options = {}) {
  const input = el('input');
  Object.assign(input, {type, name, required: true}, options);
  return {input, label: box('label', 'field', label, input)};
}

function submit(label) {
  const node = el('button', 'action', label);
  node.type = 'submit';
  return node;
}

function storeInvite(value) {
  invite = value;
  try {
    if (value) sessionStorage.setItem(inviteKey, value);
    else sessionStorage.removeItem(inviteKey);
  } catch { /* A valid link also works with session storage disabled. */ }
}

const fragment = new URLSearchParams(location.hash.slice(1));
if (fragment.has('invite')) {
  storeInvite(fragment.get('invite'));
  history.replaceState(null, '', location.pathname + location.search);
} else {
  try { invite = sessionStorage.getItem(inviteKey) || ''; } catch { /* Storage is optional. */ }
}

class HttpError extends Error {
  constructor(response, message) {
    super(message);
    this.status = response.status;
    const seconds = Number(response.headers.get('Retry-After'));
    this.retryAfter = Number.isFinite(seconds) ? Math.min(30, Math.max(1, seconds)) : 2;
  }
}

async function api(path, data) {
  const options = {credentials: 'same-origin', cache: 'no-store', headers: {Accept: 'application/json'}};
  if (data !== undefined) {
    options.method = 'POST';
    options.headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(data);
  }
  const response = await fetch(path, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new HttpError(response, payload.error || 'The request could not be completed.');
  return payload;
}

function message(text, action) {
  notice.replaceChildren(el('span', '', text));
  if (action) notice.append(action);
}

// Keep one request in flight. A failed move can be retried using its original revision.
async function perform(work, {pending, retry = true, staleGame = false} = {}) {
  if (busy) return;
  const previousFocus = screen.contains(document.activeElement) && document.activeElement.matches(':focus-visible')
    ? document.activeElement : null;
  busy = true;
  notice.replaceChildren();
  screen.inert = true;
  screen.setAttribute('aria-busy', 'true');
  const pendingBar = pending && screen.querySelector('.turn-bar');
  if (pending) {
    if (pendingBar) {
      pendingBar.dataset.pending = pending;
      notice.classList.add('sr-status');
    }
    notice.append(el('span', 'spinner'), el('span', '', pending));
  }
  try {
    await work();
    notice.replaceChildren();
  } catch (error) {
    notice.classList.remove('sr-status');
    if (staleGame && error.status === 409) {
      try {
        await loadGame();
        message('The table changed in another tab. Your latest position is shown.');
      } catch {
        message('The table changed. Reload to see your current position.', button('Reload table', () => location.reload(), 'notice-action'));
      }
    } else {
      const retryButton = retry ? button('Try again', () => perform(work, {pending, retry, staleGame}), 'notice-action') : null;
      if (retryButton && [429, 503].includes(error.status)) {
        retryButton.disabled = true;
        clearTimeout(busyTimer);
        busyTimer = setTimeout(() => { retryButton.disabled = false; }, error.retryAfter * 1000);
      }
      const description = error instanceof HttpError ? error.message : 'Connection interrupted. Check your connection and try again.';
      message(description, retryButton);
    }
  } finally {
    if (pendingBar) delete pendingBar.dataset.pending;
    notice.classList.remove('sr-status');
    screen.inert = false;
    screen.removeAttribute('aria-busy');
    busy = false;
    if (previousFocus) {
      const next = previousFocus.isConnected ? previousFocus
        : (previousFocus.matches('.undo-button') ? screen.querySelector('.undo-button:enabled') : null)
        ?? screen.querySelector('.card.playable, .pile-button.playable, .turn-bar .action')
        ?? screen.querySelector('input, button:enabled, a');
      next?.focus({preventScroll: true});
    }
  }
}

function setScreen(title, ...children) {
  document.title = title + ' · Skyjo';
  screen.replaceChildren(...children);
}

function heading(title, side, kicker) {
  return box('div', 'page-head',
    box('div', '', kicker ? el('p', 'eyebrow', kicker) : null, el('h1', '', title)), side);
}

function card(value, {label, activate} = {}) {
  const node = activate ? button('', activate, 'card playable') : el('div', 'card');
  if (label) node.setAttribute('aria-label', label);
  if (value === 'hidden') node.classList.add('back');
  else if (value === 'cleared' || value == null) {
    node.classList.add('cleared');
    node.textContent = '·';
  } else {
    node.classList.add('face', value < 0 ? 'cold' : value === 0 ? 'zero' : value < 5 ? 'low' : value < 9 ? 'mid' : 'high');
    node.textContent = value;
    node.dataset.value = value;
  }
  return node;
}

function fan() {
  const node = box('div', 'fan-art', box('div', 'fan', card(12), card(-2), card(4)));
  node.setAttribute('aria-hidden', 'true');
  return node;
}

function inviteValue(raw) {
  const text = raw.trim();
  if (text.startsWith('https://') || text.startsWith('http://')) {
    try { return new URLSearchParams(new URL(text).hash.slice(1)).get('invite') || ''; }
    catch { return ''; }
  }
  return text;
}

function welcome() {
  const copy = box('section', 'welcome-copy', el('h1', '', me.player ? 'Deal me in.' : 'Join the table.'),
    el('p', 'muted', me.player ? 'Play a full game against the AI. Keep your total low and see how you stack up with friends.' : 'Play Skyjo against the AI and track your win rate with friends. The lowest score wins.'));
  if (me.player) {
    copy.append(el('span', 'detail', 'Playing as ' + me.player.name), button('Start game', startGame));
  } else {
    const name = field('Your name', 'text', 'name', {maxLength: 32, autocomplete: 'nickname', placeholder: 'Display name'});
    const code = field('Group invite', 'password', 'invite', {placeholder: 'Paste your invite link or code', autocomplete: 'off'});
    const hint = el('p', 'detail', 'Enter your previous display name to resume your game, even after closing a private tab.');
    hint.id = 'join-name-hint';
    name.input.setAttribute('aria-describedby', hint.id);
    const form = box('form', '', name.label, hint, invite ? null : code.label, submit('Join table'));
    form.addEventListener('submit', event => {
      event.preventDefault();
      const token = invite || inviteValue(code.input.value);
      if (!token) { message('Enter the invite link or code from your host.'); return; }
      perform(async () => {
        let joined;
        try {
          joined = await api('/api/join', {invite: token, name: name.input.value.trim()});
        } catch (error) {
          if (invite && [401, 403].includes(error.status)) {
            storeInvite('');
            form.insertBefore(code.label, form.lastElementChild);
          }
          throw error;
        }
        me.player = joined.player;
        storeInvite('');
        await loadGame();
      }, {pending: 'Joining the table…', retry: false});
    });
    copy.append(form);
  }
  setScreen('Game table', box('div', 'welcome', fan(), copy));
}

function setGame(next) {
  game = next;
  keepDraw = false;
  lastPlay = null;
}

async function loadGame() {
  if (!me.player) { welcome(); return; }
  const response = await api('/api/game');
  setGame(response.game);
  if (game) renderGame(); else welcome();
}

function heldCard(view) {
  // Older active games stored their drawn or taken card only as top_card.
  return view.held_card ?? (['drawn', 'taken'].includes(view.phase) ? view.top_card : null);
}

function describePlay(action, previous, after) {
  if (action === 0 || action === 1) {
    const below = action === 0;
    const value = below ? after.boards[0][1][0] : after.boards[0][0][1];
    return {slot: below ? 4 : 1, text: 'You revealed your opening ' + value + '.'};
  }
  const replacing = action >= REPLACE_START;
  const slot = action - (replacing ? REPLACE_START : FLIP_START);
  const row = Math.floor(slot / 4), col = slot % 4;
  const old = previous.boards[0][row][col];
  const result = after.boards[0][row][col];
  const held = heldCard(previous);
  let text;
  if (replacing) {
    // A column clear or round scoring can cover the discarded card. Only
    // name a displaced hidden card when its immediate discard is still public.
    const discarded = typeof old === 'number' ? old
      : result !== 'cleared' && !['game_end', 'round_end'].includes(after.phase) ? after.discard_card : null;
    text = 'You placed ' + held + (typeof discarded === 'number' ? ' and discarded ' + discarded : ' in a face-down slot');
  } else {
    const flipped = result === 'cleared'
      ? previous.boards[0].map(line => line[col]).find(value => typeof value === 'number')
      : result;
    text = 'You discarded ' + held + (typeof flipped === 'number' ? ' and flipped ' + flipped : ' and flipped a face-down card');
  }
  if (result === 'cleared') text += '. Column ' + (col + 1) + ' cleared';
  return {slot, text: text + '.'};
}

async function adopt(response, action) {
  const previous = game;
  const previousPlay = lastPlay;
  setGame(response.game);
  const turn = game.last_ai_turn;
  const advanced = previous?.id !== game.id || previous.revision !== game.revision;
  const newTurn = advanced && turn?.revision === game.revision && turn.steps.length;
  if (Number.isInteger(action) && previous?.id === game.id && previous.round === game.round && advanced) {
    lastPlay = action === 2 || action === 3 ? previousPlay : describePlay(action, previous, newTurn ? turn.before : game);
  }
  if (newTurn
      && !matchMedia('(prefers-reduced-motion: reduce)').matches && !document.hidden) {
    // The last picture is already the committed board. Show its caption and
    // highlight while the player can make their next choice.
    notice.classList.add('sr-status');
    message('AI is playing.');
    const priorGame = previous?.id === game.id ? previous : null;
    renderGame(turn.before, null, priorGame);
    await new Promise(resolve => setTimeout(resolve, 170));
    const beat = Math.max(260, Math.min(650, 900 / turn.steps.length));
    let lastFrame = turn.before;
    for (const step of turn.steps) {
      if (document.hidden) break;
      if (step === turn.steps[turn.steps.length - 1]) {
        renderGame(null, step, priorGame, lastFrame);
        const bar = screen.querySelector('.turn-bar');
        const detail = bar.querySelector('.detail');
        const instruction = detail.textContent;
        const targets = screen.querySelectorAll('.turn-target');
        detail.textContent = step.text;
        bar.classList.add('ai-caption');
        setTimeout(() => {
          detail.textContent = instruction;
          bar.classList.remove('ai-caption');
          for (const target of targets) target.classList.remove('turn-target');
        }, beat);
        return;
      }
      renderGame(step.after, step, priorGame, lastFrame);
      lastFrame = step.after;
      await new Promise(resolve => setTimeout(resolve, beat));
    }
  }
  renderGame();
}

function startGame() {
  perform(async () => adopt(await api('/api/game', {})), {pending: 'Dealing the cards…', staleGame: true});
}

function act(action, resign = false) {
  const id = game.id;
  const revision = game.revision;
  const path = '/api/game/' + encodeURIComponent(id) + (resign ? '/resign' : '/move');
  const data = resign ? {revision} : {revision, action};
  const pending = resign ? 'Recording the result…'
    : game.phase === 'draw' ? 'Playing your move…' : 'Checking the AI’s reply…';
  perform(async () => adopt(await api(path, data), action), {pending, staleGame: true});
}

function undoLastDecision(event) {
  if (event.currentTarget.getAttribute('aria-disabled') === 'true') return;
  const path = '/api/game/' + encodeURIComponent(game.id) + '/undo';
  const revision = game.revision;
  perform(async () => {
    const response = await api(path, {revision});
    setGame(response.game);
    renderGame();
    // A fast response can redraw the control between the taps of a double tap.
    const nextUndo = screen.querySelector('.undo-button:enabled');
    if (nextUndo) {
      nextUndo.setAttribute('aria-disabled', 'true');
      setTimeout(() => nextUndo.removeAttribute('aria-disabled'), 500);
    }
  }, {pending: 'Undoing your last choice…', staleGame: true});
}

function tableActions(frame) {
  const legal = !frame && game.status === 'active' ? game.legal_actions : [];
  const canFlip = game.phase === 'drawn' && legal.some(id => id >= FLIP_START && id < REPLACE_START);
  const canChoose = canFlip && legal.some(id => id >= REPLACE_START);
  const flipping = canFlip && !(canChoose && keepDraw);
  const slots = new Map();
  if (game.phase === 'opening') {
    if (legal.includes(0)) slots.set(4, 0);
    if (legal.includes(1)) slots.set(1, 1);
  } else if (game.phase === 'drawn' || game.phase === 'taken') {
    const start = flipping ? FLIP_START : REPLACE_START;
    for (const id of legal) {
      if (id >= start && id < start + 12) slots.set(id - start, id);
    }
  }
  return {legal, canChoose, flipping, slots};
}

function board(seat, frame, step, scores, lastFrame, slots) {
  const isHuman = seat === 0;
  const name = isHuman ? 'Your board' : 'AI opponent';
  const grid = el('div', 'board-grid');
  grid.setAttribute('role', 'group');
  grid.setAttribute('aria-label', name);
  let visiblePoints = 0;
  (frame || game).boards[seat].forEach((row, r) => row.forEach((value, c) => {
    if (typeof value === 'number') visiblePoints += value;
    const index = r * 4 + c;
    const action = slots?.get(index);
    const label = (action == null ? '' : action >= REPLACE_START ? 'Place ' + heldCard(game) + ' on ' : 'Flip ')
      + 'row ' + (r + 1) + ', column ' + (c + 1) + ', ' + (value === 'hidden' ? 'face down' : value);
    const node = card(value, {label, activate: action == null ? null : () => act(action)});
    if (action != null) node.dataset.slot = index;
    else node.setAttribute('role', 'img');
    if (isHuman && lastPlay?.slot === index && (frame || !['drawn', 'taken'].includes(game.phase))) {
      node.classList.add('last-play-target');
    }
    if (step?.seat === seat && (step.column === c || (step.cell?.[0] === r && step.cell[1] === c))) {
      node.classList.add('turn-target');
    }
    if (step?.kind === 'round_end' && lastFrame.boards[seat][r][c] !== value) {
      node.classList.add('turn-target');
    }
    grid.append(node);
  }));
  const points = box('div', 'points', el('strong', 'visible-points', 'Visible ' + visiblePoints),
    el('span', 'game-points', 'Game ' + scores[seat]));
  return box('section', 'player-board ' + (isHuman ? 'human' : 'ai'),
    box('div', 'card-heading', el('h2', '', name), points), grid);
}

function pile(value, label, aria, activate) {
  const node = activate ? button('', activate, 'pile-button playable') : el('div', 'pile');
  node.setAttribute('aria-label', aria);
  if (!activate) node.setAttribute('role', 'img');
  const face = card(value);
  face.setAttribute('aria-hidden', 'true');
  node.append(face, el('span', 'pile-label', label));
  return node;
}

function piles(frame, step, {legal, canChoose, flipping}) {
  const view = frame || game;
  const held = heldCard(view);
  const top = view.discard_card ?? (held == null ? view.top_card : null);
  const deck = pile('hidden', 'Draw · ' + view.draw_count, 'Draw pile, ' + view.draw_count + ' cards left',
    legal.includes(2) ? () => act(2) : null);
  deck.classList.add('deck-stack');
  let discardAction, description = 'Discard pile, ' + (top ?? 'empty');
  if (legal.includes(3)) {
    description = 'Discard pile, take ' + top;
    discardAction = () => act(3);
  } else if (canChoose) {
    description += '. Discard your ' + held + ' and flip a face-down card.';
    discardAction = event => selectKeep(false, event);
  }
  const discard = pile(top, 'Discard pile', description, discardAction);
  discard.classList.add('discard-stack');
  const handLabel = held == null ? 'Hand' : frame ? 'AI hand' : 'Your card';
  const hand = canChoose
    ? pile(held, 'Keep ' + held, 'Keep ' + held + ' to replace a board card', event => selectKeep(true, event))
    : pile(held, handLabel, held == null ? 'Empty hand' : handLabel + ', ' + (held === 'hidden' ? 'face down' : held));
  hand.classList.add('hand-slot');
  if (held == null) hand.classList.add('hand-empty');
  if (canChoose) {
    hand.setAttribute('aria-pressed', String(!flipping));
    discard.setAttribute('aria-pressed', String(flipping));
    if (!flipping) discard.classList.add('discard-destination');
  }
  if (frame && held != null) hand.classList.add('turn-target');
  if (step?.kind === 'draw') deck.classList.add('turn-target');
  if (step?.kind === 'take') discard.classList.add('turn-target');
  return box('div', 'piles', deck, discard, hand);
}

function selectKeep(keep, event) {
  if (busy) return;
  if (keepDraw !== keep) {
    keepDraw = keep;
    notice.replaceChildren();
    renderGame();
  }
  if (event.detail === 0) screen.querySelector('.human .card.playable')?.focus({preventScroll: true});
}

function turnBar({canChoose, flipping}) {
  let title, text, control;
  if (game.status !== 'active') {
    title = {win:'You won!', loss:'AI wins.', tie:'A tied game.'}[game.result] || 'Game complete.';
    text = game.status === 'resigned' ? 'You resigned. This game counts as a loss.'
      : 'Final score · You ' + game.scores[0] + ' · AI ' + game.scores[1];
    control = button('New game', startGame);
  } else if (game.phase === 'round_end') {
    title = 'Round ' + game.round + ' complete.';
    text = 'Round points · You ' + game.round_scores[0] + ' · AI ' + game.round_scores[1];
    control = button('Deal next round', () => act('next_round'));
  } else {
    const instructions = {
      opening: ['Reveal your second card.', 'Choose the highlighted card below or to the right of your first card.'],
      draw: ['Draw or take the discard.', 'Choose a pile to pick up a card.'],
      drawn: flipping
        ? ['Discard and flip.', 'Tap a highlighted card to flip it.' + (canChoose ? ' Tap your drawn card to keep it instead.' : '')]
        : ['Place your ' + heldCard(game) + '.', 'Tap a highlighted card to replace it.' + (canChoose ? ' Tap the discard pile to switch back.' : '')],
      taken: ['Place your ' + heldCard(game) + '.', 'Tap a highlighted card to replace it.']
    };
    [title, text] = instructions[game.phase];
  }
  return box('section', 'turn-bar', box('div', '', el('h2', '', title), el('p', 'detail', text)), control);
}

function lastAiTurn(view) {
  const turn = view?.last_ai_turn;
  const moves = turn ? turn.steps.map(step => step.text) : view?.ai_moves;
  if (!moves?.length) return null;
  const title = turn && turn.round !== game.round ? 'Last AI turn · Round ' + turn.round : 'Last AI turn';
  return box('section', 'recap', el('h2', '', title),
    box('ol', '', ...moves.map(move => el('li', '', move))));
}

function gameTools(view, playingBack) {
  const tools = box('div', 'game-tools', el('span', 'detail', 'Playing as ' + me.player.name));
  if (view.status === 'active' && Number.isInteger(view.undos_remaining)) {
    const undo = button('Undo · ' + view.undos_remaining + ' left', undoLastDecision, 'secondary undo-button');
    undo.disabled = playingBack || !view.can_undo || view.undos_remaining === 0;
    undo.title = view.undos_remaining === 0 ? 'Both undos have been used.'
      : view.can_undo ? 'Take back your last choice and any AI reply.'
      : 'Available after your first choice in this round.';
    tools.append(undo);
  }
  return tools;
}

function renderGame(frame = null, step = null, previous = null, lastFrame = null) {
  // Cumulative scores are posted when the engine closes the round. Publish them
  // after playback so a final score never precedes the decisive AI move.
  const scores = frame ? previous?.scores ?? [0, 0] : game.scores;
  const actions = tableActions(frame);
  const stage = box('div', 'felt' + (frame ? ' ai-playing' : ''),
    board(0, frame, step, scores, lastFrame, actions.slots), piles(frame, step, actions), board(1, frame, step, scores, lastFrame));
  const bar = frame
    ? box('section', 'turn-bar ai-caption', box('div', '', el('h2', '', 'AI’s turn'), el('p', 'detail', step?.text ?? 'Choosing a move…')))
    : turnBar(actions);
  const toolsView = frame && previous ? previous : game;
  const resign = toolsView.status === 'active' ? button('Resign game', () => document.querySelector('#resign').showModal(), 'text-button') : null;
  const progress = frame ? (previous?.round === game.round ? previous : null) : game;
  const history = box('div', 'table-history', lastAiTurn(frame ? previous : game), lastPlay ? el('p', 'human-recap', lastPlay.text) : null);
  setScreen('Game table', heading('Game table', gameTools(toolsView, Boolean(frame)), 'Round ' + game.round),
    box('div', 'table-frame', stage, bar, progress ? roundProgress(progress) : null),
    box('div', 'table-foot', history, resign));
}

function roundProgress(game) {
  const progress = game.progress;
  if (!progress) return null;
  const {last_revealer: last, turns_without_reveal: turns, limit, ending_reason: ending, closer} = progress;
  const rule = button('No-progress house rule', () => {
    document.querySelector('#rules').showModal();
    document.querySelector('#no-progress-rule').focus();
  }, 'text-button');
  const stats = el('div', 'progress-stats');
  stats.append(box('span', '', 'Last to reveal · ', el('strong', '', {human:'You', ai:'AI'}[last] || 'No player yet')),
    box('span', '', 'Turns without a reveal · ', el('strong', '', 'You ' + turns[0] + ' · AI ' + turns[1])));
  const panel = box('section', 'round-progress', box('div', 'progress-line', stats, rule));
  panel.setAttribute('aria-label', 'Reveal progress');

  const complete = game.phase === 'round_end' || game.phase === 'game_end';
  let note = '';
  if (ending === 'no_progress') {
    const who = closer === 'human' ? 'You went' : 'The AI went';
    note = who + ' ' + (limit + 1) + ' turns without a reveal. ';
    if (complete) {
      const [you, ai] = progress.doubled;
      note += you && ai ? 'Both round scores doubled.' : you ? 'Your round score doubled.' : 'The AI’s round score doubled.';
    } else if (game.status === 'active') {
      note += closer === 'human' ? 'The AI gets the final turn.' : 'You get the final turn.';
    }
  } else if (game.status === 'active' && !ending && Math.max(...turns) >= limit) {
    if (turns[0] >= limit && turns[1] >= limit) note = 'The next player to finish a turn without a reveal triggers the final turn.';
    else note = turns[0] >= limit ? 'Reveal on your next turn to keep the round open.' : 'The AI must reveal on its next turn to keep the round open.';
  }
  if (note) panel.append(el('p', 'progress-note', note.trim()));
  return panel;
}

function dateString(value) {
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? String(value) : date.toLocaleString(undefined, {dateStyle: 'medium', timeStyle: 'short'});
}

async function standings() {
  if (!me.player && !me.admin) {
    setScreen('Standings', heading('Standings'), box('section', 'panel empty',
      el('h2', '', 'Join to see the standings.'),
      el('p', 'muted', 'Use your group invitation to take a seat.'),
      link('Join table', '/')));
    return;
  }
  const {standings: rows} = await api('/api/standings');
  const header = heading('Standings');
  if (!rows.length) {
    setScreen('Standings', header, box('section', 'panel empty', el('h2', '', 'The table is open.'),
      el('p', 'muted', 'Finished games will appear here.'), link('Game table', '/')));
    return;
  }
  const headings = ['Player','Games','Wins','Losses','Resigned','Ties','Win rate'];
  const thead = el('tr');
  for (const [i, title] of headings.entries()) {
    const cell = el('th', i ? 'numeric' : '', title);
    cell.scope = 'col';
    thead.append(cell);
  }
  const body = el('tbody');
  for (const row of rows) {
    const name = el('th', '', row.name);
    name.scope = 'row';
    const score = row.win_rate == null ? '—' : new Intl.NumberFormat(undefined, {style: 'percent', maximumFractionDigits: 1}).format(row.win_rate);
    body.append(box('tr', '', name, ...[row.games,row.wins,row.losses,row.resignations,row.ties,score].map(value => el('td','numeric',value))));
  }
  setScreen('Standings', header, box('div','table-frame table-scroll', box('table','',box('thead','',thead),body)),
    el('p','table-note','Win rate is wins plus half the ties, divided by games played. Losses include resignations.'));
}

function login() {
  const secret = field('Admin secret', 'password', 'secret', {autocomplete: 'current-password'});
  const form = box('form', 'login-form', secret.label, submit('Sign in'));
  form.addEventListener('submit', event => {
    event.preventDefault();
    perform(async () => { await api('/api/admin/login', {secret: secret.input.value}); me.admin = true; await admin(); },
      {pending: 'Signing in…', retry: false});
  });
  setScreen('Admin', heading('Game review'), box('div', 'panel', form));
}

function moderation(row) {
  const reason = field(row.hidden ? 'Restoration reason' : 'Exclusion reason', 'text', 'reason', {maxLength: 200});
  const form = box('form','moderate-form',reason.label,submit(row.hidden ? 'Restore result' : 'Exclude result'));
  form.addEventListener('submit', event => {
    event.preventDefault();
    perform(async () => {
      await api('/api/admin/games/' + encodeURIComponent(row.id) + '/moderate', {hidden: !row.hidden, reason: reason.input.value.trim()});
      await admin();
    }, {pending: 'Updating result…', retry: false});
  });
  return box('details','moderate',el('summary','',row.hidden ? 'Restore to standings' : 'Exclude from standings'),form);
}

function matchPanel(row) {
  const path = '/api/admin/games/' + encodeURIComponent(row.id);
  const result = row.status === 'active' ? 'In progress' : ({win:'Win', loss:'Loss', tie:'Tie'}[row.result] || row.status);
  const meta = [dateString(row.updated_at), 'Round ' + row.round, 'Player ' + row.scores[0] + ' · AI ' + row.scores[1], row.opponent_id];
  if (row.status === 'resigned') meta.push('Resigned');
  if (row.hidden) meta.push('Excluded' + (row.reason ? ' · ' + row.reason : ''));
  const rowHead = box('div', 'match-row', el('h2', '', row.name + ' · ' + result),
    link('Download replay', path + '/replay', 'text-button'));
  return box('article','panel',rowHead,box('div','match-details',...meta.map(value => el('span','',value))),
    row.status === 'active' ? null : moderation(row));
}

async function admin() {
  if (!me.admin) { login(); return; }
  const {games} = await api('/api/admin/games');
  const signout = button('Sign out', () => perform(async () => {
    await api('/api/admin/logout', {}); me.admin = false; login();
  }), 'text-button');
  const controls = box('div','button-row',link('Export results','/api/admin/export'),signout);
  setScreen('Game review', heading('Game review',controls), games.length
    ? box('div','admin-list',...games.map(matchPanel))
    : box('div','panel empty',el('h2','','No games yet.')));
}

document.querySelector('#help').addEventListener('click', () => document.querySelector('#rules').showModal());
for (const close of document.querySelectorAll('[data-close]')) close.addEventListener('click', () => close.closest('dialog').close());
document.querySelector('#confirm-resign').addEventListener('click', () => { document.querySelector('#resign').close(); act(null, true); });
document.addEventListener('keydown', event => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || busy || !event.target.matches('.card.playable')) return;
  const offset = {ArrowLeft:-1, ArrowRight:1, ArrowUp:-4, ArrowDown:4}[event.key];
  if (offset === undefined) return;
  const current = Number(event.target.dataset.slot);
  let next = current + offset;
  while (next >= 0 && next < 12 && (Math.abs(offset) === 4 || Math.floor(next / 4) === Math.floor(current / 4))) {
    const target = screen.querySelector('[data-slot="' + next + '"]');
    if (target) { event.preventDefault(); target.focus(); break; }
    next += offset;
  }
});

const currentLink = route === '/' ? '#play-link' : route === '/standings' ? '#scores-link' : null;
if (currentLink) document.querySelector(currentLink).setAttribute('aria-current', 'page');
perform(async () => {
  me = await api('/api/me');
  if (route === '/admin') await admin();
  else if (route === '/standings') await standings();
  else await loadGame();
});
