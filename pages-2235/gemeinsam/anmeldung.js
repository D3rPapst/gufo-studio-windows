// gufo-Seiten: Anmeldung (2.0.3, Nutzerverwaltung). Ein Baustein für alle Seiten, nach sprache.js einbinden:
//   <script src="../gemeinsam/anmeldung.js"></script>
// Holt GET /router/me. Antwort 200: window.gufoNutzer = {name, rolle, bereiche, filter, auth, quelle, verwaltung};
// zeigt rechts in der Leiste Name + „Abmelden“ (nur bei Anmeldung per Cookie/Token; bei auth = off oder lokal bleibt
// die Leiste wie bisher), blendet Kacheln (Startseite, a.kachel[data-pfad]) und Menüpunkte aus, deren Bereich der
// Nutzer nicht darf, und zeigt Admins den Menüpunkt „Verwaltung“. Antwort 401: weiter zu /login/?zurueck=<diese Seite>.
// Außerdem: antwortet der eigene Router später mit 401 (Sitzung abgelaufen), geht es ebenfalls zur Anmeldung.
// Texte: [gemeinsam] anmeldung.* (sprache.js teilt nur [gemeinsam] und [faehigkeiten] mit allen Seiten).
// Ereignis window "gufo-nutzer" (detail = Nutzer), wenn /router/me gelesen ist. window.gufoDarf(pfad) = darf der
// Nutzer die Seite <pfad> (Ordnername)?
// 2.0.4: „Passwort ändern“ neben „Abmelden“ (nur Rolle admin/nutzer mit Cookie-Sitzung, nie lokal/Partner):
// kleiner Dialog (altes, neues, Wiederholung) → POST /router/me/passwort {alt, neu}; Texte [gemeinsam] anmeldung.passwort.*.
// 2.2.33: Anmeldung über einen vorgeschalteten Anmelde-Proxy ([router] proxy-login). /router/me bringt "proxy_login"
// {aktiv, kopfzeilen, verknuepft, email, seit, sitzung, kopfzeilen_email, kopfzeilen_konto, abmelden_url, admins,
// admin_ausgenommen}. admins = false (Vorgabe, proxy-login-admins = off): Admin-Konten werden nicht durchgereicht,
// der Dialog sagt das dazu. Knopf „Anmelde-Konto“
// neben „Passwort ändern“ (nur wenn verknüpft oder die Anfrage über den Proxy kommt): Dialog mit Erklärung und
// „Jetzt verknüpfen“ (POST /router/me/verknuepfung) bzw. „Verknüpfung lösen“ (DELETE). Abmelden: nennt der Router in der
// Antwort "weiter" (Abmelde-Adresse des Proxys), geht es dorthin, sonst meldet der Proxy sofort wieder an.
// Texte [gemeinsam] anmeldung.konto.*.
// 2.2.35: automatisch angelegte Konten. "proxy_login" bringt zusätzlich (alles optional, ältere Router ohne diese
// Felder bleiben wie bisher): auto (Router legt für eine Anmeldung ohne Konto selbst ein Konto an), automatisch (dieses
// Konto wurde so angelegt: Hinweis im Dialog, kein „Passwort ändern“, weil es kein Passwort hat), auto_status
// ("limit"/"entfernt", nur in der 401-Antwort, zeigt die Anmeldeseite), anbieter_name (Anzeigename des Anmelde-Dienstes
// aus dem Preset, sonst neutrale Wörter). Knopf „Anderes Anmelde-Konto“ bzw. „Anderes {name}-Konto“ in der Leiste und
// im Dialog, wenn die Anfrage über den Proxy kommt und abmelden_url eine http(s)-Adresse ist: erst POST /logout, dann
// zur Abmelde-Adresse. Dialog „Anmelde-Konto“: Überschrift und erste Zeile je Zustand (verknüpft = Bestätigung,
// frei = Aufforderung, anderes Anmelde-Konto als das verknüpfte = Hinweis).
// 2.2.35 (31.12.): „Konto löschen“ neben „Abmelden“, wenn /router/me "konto_loeschen" bringt ({moeglich, passwort,
// letzter_admin, partner}; ältere Router ohne das Feld: kein Knopf). Eigener Dialog (kein confirm): Erklärung, was alles
// gelöscht wird, Nutzername zur Bestätigung, Passwort nur bei Konten mit Passwort → POST /router/me/loeschen
// {bestaetigung, passwort}. Danach Meldung (auch ob der zweite Rechner schon mitgelöscht hat) und weiter zur
// Abmelde-Adresse des Anmelde-Dienstes ("weiter") bzw. /login/?geloescht=1. Texte [gemeinsam] anmeldung.loeschen.*.
// 2.2.35: Sitzung beim vorgeschalteten Anmelde-Dienst abgelaufen: der Dienst antwortet auf Aufrufe an diesen Router mit
// einer Umleitung (302). Alle fetch-Aufrufe an die eigene Adresse laufen deshalb mit redirect: 'manual'; eine Umleitung
// (Antwort-Typ opaqueredirect) lädt die Seite neu, dann meldet der Dienst wieder an. Höchstens einmal in 10 s
// (sessionStorage gufo.neuLaden), sonst bekommt die Seite die Antwort wie bisher. Aufrufe an den Partner-Rechner und
// Aufrufe mit eigenem redirect bleiben unberührt; EventSource/WebSocket sehen keine Umleitung.
(function () {
  const T = (k, d, v) => window.gufoT ? gufoT('gemeinsam.anmeldung.' + k, d, v) : d;
  // Seite (Ordnername, deutsch und englisch) -> Bereich wie im Router (auth.cpp PageArea).
  const BEREICH = { bild: 'bild', picture: 'bild', hochskalieren: 'bild', schritte: 'bild', steps: 'bild',
                    video: 'video', lipsync: 'video', objekt: '3d', object: '3d',
                    stimme: 'stimme', voice: 'stimme', stimmwandel: 'stimme', transkript: 'stimme', transcript: 'stimme', hoertest: 'stimme', 'stimme-freistellen': 'stimme', 'isolate-voice': 'stimme',
                    musik: 'musik', music: 'musik', ablage: 'ablage', ergebnisse: 'ablage', chat: 'text',
                    // 2.2.12: /v1/vision/* ist im Router Bereich bild (auth.cpp Classify); /pruefen/ fragt zusätzlich ein Chatmodell (text).
                    freistellen: 'bild', pruefen: 'bild',
                    geraeusche: 'musik',   // 2.2.15: Geräusche = /v1/audio/foley (im Router Bereich musik)
                    'audio-beschreiben': 'text', 'describe-audio': 'text',   // 15.11.: Audio beschreiben = /v1/chat/completions (Bereich text)
                    speicher: 'status', memory: 'status', pool: 'status', status: 'status', nacht: 'status', night: 'status' };
  const hier = () => location.pathname + location.search;
  const zurLogin = () => {
    if (/^\/login\/?/.test(location.pathname)) return;
    location.href = '/login/?zurueck=' + encodeURIComponent(hier());
  };
  let nutzer = null;
  // 2.2.35: nach „Konto löschen“ führt nur noch „Weiter“ von der Seite (ein 401 anderer Aufrufe nicht zur Anmeldung).
  let kontoWeg = false;

  function darf(pfad) {
    if (!nutzer || nutzer.auth === 'off' || nutzer.rolle === 'admin') return true;
    const b = BEREICH[pfad];
    return !b || (nutzer.bereiche || []).includes(b);
  }

  // Kacheln (Startseite) und Menüpunkte, die der Nutzer nicht darf, verschwinden; der Rest bleibt wie er ist.
  function ausblenden() {
    if (!nutzer || nutzer.auth === 'off') return;
    for (const a of document.querySelectorAll('a.kachel[data-pfad], .gufo-navi-links a[data-pfad]')) {
      if (!darf(a.dataset.pfad)) a.hidden = true;
    }
    // Gruppen ohne sichtbare Kachel (Startseite): Überschrift mit ausblenden.
    for (const gruppe of document.querySelectorAll('.kacheln')) {
      if (![...gruppe.querySelectorAll('a.kachel')].some(a => !a.hidden)) {
        gruppe.hidden = true;
        const h = gruppe.previousElementSibling;
        if (h && /^H[1-6]$/.test(h.tagName)) h.hidden = true;
      }
    }
  }

  function leiste() {
    if (!nutzer || document.querySelector('.gufo-nutzer')) return;
    const quelle = nutzer.quelle;
    const bar = document.querySelector('.gufo-navi');
    if (!bar) return;
    // Verwaltung: Menüpunkt für Admins (Sitzung oder lokal), auch bei auth = off vom Rechner selbst.
    if (nutzer.verwaltung || quelle === 'loopback' || (quelle === 'off' && /^(127\.|localhost$|\[::1\]$)/.test(location.hostname))) {
      const links = bar.querySelector('.gufo-navi-links');
      if (links && !links.querySelector('a[data-pfad="verwaltung"]')) {
        const a = document.createElement('a'); a.dataset.pfad = 'verwaltung'; a.href = '/verwaltung/';
        a.dataset.t = 'gemeinsam.navi.verwaltung'; a.textContent = T('verwaltung', 'Verwaltung');
        if (/^\/verwaltung\//.test(location.pathname)) a.setAttribute('aria-current', 'page');
        links.append(a);
      }
    }
    if (quelle !== 'cookie' && quelle !== 'bearer' && quelle !== 'proxy') return;   // off/lokal: Leiste wie bisher
    const box = document.createElement('span'); box.className = 'gufo-nutzer';
    const name = document.createElement('span'); name.className = 'gufo-nutzer-name';
    name.textContent = nutzer.name; name.title = T('rolle.' + nutzer.rolle, nutzer.rolle);
    const ab = document.createElement('button'); ab.type = 'button'; ab.className = 'gufo-nutzer-ab';
    ab.textContent = T('abmelden', 'Abmelden'); ab.dataset.t = 'gemeinsam.anmeldung.abmelden';
    ab.onclick = async () => {
      ab.disabled = true;
      let weiter = '';
      try {
        const r = await fetch('/logout', { method: 'POST', cache: 'no-store' });
        const d = await r.json().catch(() => ({}));
        // Nur eine http(s)-Adresse aus dem Preset des Routers; alles andere bleibt bei der Anmeldeseite.
        if (d && typeof d.weiter === 'string' && /^https?:\/\//i.test(d.weiter)) weiter = d.weiter;
      } catch (e) {}
      location.href = weiter || '/login/';
    };
    box.append(name);
    if ((quelle === 'cookie' || quelle === 'proxy') && (nutzer.rolle === 'admin' || nutzer.rolle === 'nutzer')) {
      const pw = document.createElement('button'); pw.type = 'button'; pw.className = 'gufo-nutzer-ab';
      pw.textContent = T('passwort.knopf', 'Passwort ändern'); pw.dataset.t = 'gemeinsam.anmeldung.passwort.knopf';
      pw.onclick = passwortDialog;
      // 2.2.35: automatisch angelegte Konten haben kein Passwort, bis der Admin eines setzt (proxy_login.passwort);
      // „Passwort ändern“ fragt nach dem alten und nützt ohne Passwort nichts.
      if (!(nutzer.proxy_login && nutzer.proxy_login.automatisch && !nutzer.proxy_login.passwort)) box.append(pw);
      // 2.2.33: Anmelde-Konto verknüpfen / lösen, wenn der Router einen Anmelde-Proxy kennt und es etwas zu tun gibt.
      const p = nutzer.proxy_login;
      if (p && p.aktiv && (p.verknuepft || p.kopfzeilen)) {
        const ko = document.createElement('button'); ko.type = 'button'; ko.className = 'gufo-nutzer-ab';
        ko.textContent = T('konto.knopf', 'Anmelde-Konto'); ko.dataset.t = 'gemeinsam.anmeldung.konto.knopf';
        ko.onclick = kontoDialog;
        box.append(ko);
      }
      // 2.2.35: beim Anmelde-Dienst abmelden und ein anderes Konto wählen (nur mit Abmelde-Adresse aus dem Preset).
      if (abmeldenUrl(p)) {
        const an = document.createElement('button'); an.type = 'button'; an.className = 'gufo-nutzer-ab';
        an.textContent = anderesText(p);
        an.onclick = () => anderesKonto(p, an);
        box.append(an);
      }
    }
    // 2.2.35: Konto selbst löschen (auch mit Token-Anmeldung; der Router entscheidet, ob es geht).
    const kl = nutzer.konto_loeschen;
    if (kl && (kl.moeglich || kl.letzter_admin)) {
      const lo = document.createElement('button'); lo.type = 'button'; lo.className = 'gufo-nutzer-ab gufo-nutzer-loeschen';
      lo.textContent = T('loeschen.knopf', 'Konto löschen'); lo.dataset.t = 'gemeinsam.anmeldung.loeschen.knopf';
      lo.onclick = loeschenDialog;
      box.append(lo);
    }
    box.append(ab);
    const sprache = bar.querySelector('.sprachwahl');
    if (sprache) sprache.before(box); else bar.append(box);
    const css = document.createElement('style');
    css.textContent = `.gufo-nutzer{display:inline-flex;align-items:center;gap:6px;margin-left:auto;flex:none;font-size:13px;color:var(--muted,#6b6b70)}
.gufo-nutzer+.sprachwahl{margin-left:0}
.gufo-nutzer-name{font-weight:600;color:var(--text,#1d1d1f);max-width:120px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.gufo-nutzer-ab{font:inherit;font-size:13px;min-height:36px;padding:4px 10px;border-radius:8px;cursor:pointer;background:transparent;color:var(--muted,#6b6b70);border:1px solid var(--line,#dcdcd7)}
.gufo-nutzer-ab:hover{color:var(--text,#1d1d1f);border-color:var(--muted,#6b6b70)}
@media (max-width:640px),(pointer:coarse){.gufo-nutzer-ab{min-height:44px}.gufo-nutzer-name{max-width:80px}}`;
    document.head.append(css);
  }

  // 2.2.35 „Anderes Anmelde-Konto“: Abmelde-Adresse des Anmelde-Dienstes, nur wenn die Anfrage über den Proxy kommt und
  // der Router eine http(s)-Adresse nennt (gleiche Prüfung wie beim Abmelden); sonst '' = kein Knopf.
  const abmeldenUrl = p => (p && p.aktiv && p.kopfzeilen && typeof p.abmelden_url === 'string' && /^https?:\/\//i.test(p.abmelden_url)) ? p.abmelden_url : '';
  const anderesText = p => {
    const an = p && typeof p.anbieter_name === 'string' ? p.anbieter_name.trim() : '';
    return an ? T('konto.anderes.name', 'Anderes {name}-Konto', { name: an }) : T('konto.anderes', 'Anderes Anmelde-Konto');
  };
  // Der Klick meldet beim Anmelde-Dienst ab; die gufo-Sitzung endet vorher (POST /logout wie der Abmelden-Knopf).
  async function anderesKonto(p, knopf) {
    const ziel = abmeldenUrl(p);
    if (!ziel) return;
    if (!confirm(T('konto.anderes.frage', 'Du wirst bei gufo und beim Anmelde-Dienst abgemeldet. Danach kannst du dich mit einem anderen Konto anmelden. Weiter?'))) return;
    if (knopf) knopf.disabled = true;
    let weiter = '';
    try {
      const r = await fetch('/logout', { method: 'POST', cache: 'no-store' });
      const d = await r.json().catch(() => ({}));
      if (d && typeof d.weiter === 'string' && /^https?:\/\//i.test(d.weiter)) weiter = d.weiter;
    } catch (e) {}
    location.href = weiter || ziel;
  }

  // 2.2.33 Anmelde-Konto: verknüpfen / lösen. Der Stand kommt jedes Mal frisch aus /router/me.
  async function kontoDialog() {
    let dlg = document.querySelector('.gufo-konto');
    if (!dlg) {
      dlg = document.createElement('dialog'); dlg.className = 'gufo-konto';
      dlg.innerHTML = '<form method="dialog">'
        + '<h3 data-t="gemeinsam.anmeldung.konto.titel">Anmelde-Konto verknüpfen</h3>'
        + '<p class="gufo-konto-stand"></p>'
        + '<p class="gufo-konto-text gufo-konto-auto" hidden data-t="gemeinsam.anmeldung.konto.automatisch">Dieses gufo-Konto wurde automatisch für deine Anmeldung angelegt. Es hat eingeschränkte Rechte; der Admin kann sie ändern.</p>'
        + '<p class="gufo-konto-text" data-t="gemeinsam.anmeldung.konto.erklaerung">Dieser gufo-Rechner steht hinter einem Anmelde-Dienst (zum Beispiel „Mit Google anmelden“). Ist dein gufo-Konto mit deinem Anmelde-Konto dort verknüpft, meldet gufo dich ohne Passwort an, sobald du über diesen Dienst kommst. Deine Rechte, Bereiche und dein Tageslimit bleiben gleich.</p>'
        + '<p class="gufo-konto-text gufo-konto-warn" data-t="gemeinsam.anmeldung.konto.warnung">Wichtig: Wer in dein Anmelde-Konto kommt, kommt dann auch in dein gufo-Konto. Verknüpfe nur dein eigenes Konto.</p>'
        + '<p class="gufo-konto-meldung" aria-live="polite"></p>'
        + '<div class="gufo-konto-knoepfe"><button type="button" class="haupt tun"></button>'
        + '<button type="button" class="anderes" hidden></button>'
        + '<button type="button" class="zu" data-t="gemeinsam.anmeldung.konto.zu">Schließen</button></div></form>';
      document.body.append(dlg);
      const css = document.createElement('style');
      css.textContent = `.gufo-konto{border:1px solid var(--line,#dcdcd7);border-radius:12px;background:var(--card,#fff);color:var(--text,#1d1d1f);padding:16px;max-width:min(460px,92vw)}
.gufo-konto::backdrop{background:rgba(0,0,0,.4)}
.gufo-konto h3{margin:0 0 8px;font-size:16px}
.gufo-konto-text{font-size:14px;margin:8px 0}
.gufo-konto-warn{border-left:4px solid var(--warn,#a15c00);padding-left:10px}
.gufo-konto-stand{font-size:14px;font-weight:600;margin:4px 0 10px}
.gufo-konto-ok .gufo-konto-stand{color:var(--ok,#1e7a3c)}
.gufo-konto-fremd .gufo-konto-stand{border-left:4px solid var(--warn,#a15c00);padding-left:10px}
.gufo-konto-ok .gufo-konto-text{color:var(--muted,#6b6b70);font-size:13px}
.gufo-konto-ok .gufo-konto-warn{border-left-color:var(--line,#dcdcd7)}
.gufo-konto-auto{border-left:4px solid var(--accent,#5b4fc4);padding-left:10px}
.gufo-konto [hidden]{display:none}
.gufo-konto-meldung{font-size:14px;min-height:20px;margin:10px 0 0}
.gufo-konto-meldung.err{color:var(--err,#b3261e);font-weight:600}.gufo-konto-meldung.ok{color:var(--ok,#1e7a3c);font-weight:600}
.gufo-konto-knoepfe{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}
.gufo-konto-knoepfe button{font:inherit;font-size:14px;min-height:40px;padding:4px 14px;border-radius:8px;cursor:pointer;background:transparent;color:var(--text,#1d1d1f);border:1px solid var(--line,#dcdcd7)}
.gufo-konto-knoepfe button.haupt{background:var(--accent,#5b4fc4);color:var(--on-accent,#fff);border-color:var(--accent,#5b4fc4);font-weight:600}
.gufo-konto-knoepfe button:disabled{opacity:.6;cursor:default}
@media (max-width:640px),(pointer:coarse){.gufo-konto-knoepfe button{min-height:44px}}`;
      document.head.append(css);
      dlg.querySelector('button.zu').onclick = () => dlg.close();
      if (window.gufoSprache) gufoSprache.apply(dlg);
    }
    const stand = dlg.querySelector('.gufo-konto-stand'), tun = dlg.querySelector('button.tun');
    const kopf = dlg.querySelector('h3'), autoText = dlg.querySelector('.gufo-konto-auto'), anderes = dlg.querySelector('button.anderes');
    const meldung = dlg.querySelector('.gufo-konto-meldung');
    const melden = (text, art) => { meldung.textContent = text; meldung.className = 'gufo-konto-meldung' + (art ? ' ' + art : ''); };
    const datum = s => s ? new Date(s * 1000).toLocaleDateString() : '';
    const zeigen = p => {
      tun.hidden = false; tun.disabled = false; tun.onclick = null;
      // 2.2.35: Überschrift und erste Zeile sagen je Zustand eindeutig, was los ist (verknüpft wurde sonst als
      // Fehlermeldung gelesen). data-t/data-t-de mitsetzen, damit ein Sprachwechsel die richtige Überschrift nimmt.
      const titel = (k, de) => { kopf.textContent = T(k, de); kopf.dataset.t = 'gemeinsam.anmeldung.' + k; kopf.dataset.tDe = de; };
      titel('konto.titel', 'Anmelde-Konto verknüpfen');
      dlg.classList.remove('gufo-konto-ok', 'gufo-konto-fremd');
      autoText.hidden = !p.automatisch;
      const url = abmeldenUrl(p);
      anderes.hidden = !url; anderes.disabled = false; anderes.textContent = anderesText(p);
      anderes.onclick = url ? () => anderesKonto(p, anderes) : null;
      // Die gerade ankommende Kennung des Anmelde-Dienstes gehört nicht zu diesem gufo-Konto.
      const fremd = !!p.kopfzeilen && (p.kopfzeilen_konto === 'frei' || p.kopfzeilen_konto === 'anderes');
      // Admin-Konto und der Router reicht Admins nicht durch: Verknüpfen geht, meldet aber nicht an.
      const adminAus = nutzer && nutzer.rolle === 'admin' && p.admins === false;
      const adminText = adminAus ? ' ' + T('konto.admin', 'Hinweis: Admin-Konten melden sich immer mit dem gufo-Passwort an. Die Verknüpfung wirkt für dieses Konto erst, wenn im Preset proxy-login-admins = on steht.') : '';
      if (p.verknuepft) {
        const ja = T('konto.stand.ja', 'Verknüpft mit {email} seit {datum}.', { email: p.email || '?', datum: datum(p.seit) });
        if (fremd) {
          // Angemeldet (mit Passwort), aber beim Anmelde-Dienst gerade mit einem anderen Konto unterwegs.
          titel('konto.titel.fremd', 'Achtung: anderes Anmelde-Konto');
          dlg.classList.add('gufo-konto-fremd');
          stand.textContent = T('konto.stand.fremd', 'Du bist gerade mit einem anderen Anmelde-Konto hier ({email}); dieses ist mit diesem gufo-Konto nicht verknüpft.', { email: p.kopfzeilen_email || '?' }) + ' ' + ja + adminText;
        } else if (adminAus) {
          // Verknüpft, aber der Router reicht Admins nicht durch: keine „Erledigt“-Zusage.
          titel('konto.titel.ja', 'Anmelde-Konto ist verknüpft');
          stand.textContent = ja + adminText;
        } else {
          titel('konto.titel.ja', 'Anmelde-Konto ist verknüpft');
          dlg.classList.add('gufo-konto-ok');
          stand.textContent = (p.email ? T('konto.stand.erledigt', 'Erledigt: gufo meldet dich künftig ohne Passwort an, wenn du mit {email} kommst.', { email: p.email })
                                       : T('konto.stand.erledigt.ohne', 'Erledigt: gufo meldet dich künftig ohne Passwort an, wenn du über den Anmelde-Dienst kommst.'))
            + (p.seit ? ' ' + T('konto.stand.seit', 'Verknüpft seit {datum}.', { datum: datum(p.seit) }) : '');
        }
        tun.textContent = T('konto.loesen', 'Verknüpfung lösen');
        tun.onclick = async () => {
          if (!confirm(p.automatisch ? T('konto.frage.loesen.auto', 'Verknüpfung wirklich lösen? Dieses Konto wurde automatisch angelegt und hat kein Passwort: Du kommst danach nicht mehr hinein, und für deine Anmeldung wird kein neues Konto angelegt. Nur der Admin kann das wieder zulassen.')
                     : p.sitzung ? T('konto.frage.loesen.sitzung', 'Verknüpfung lösen? Du wirst abgemeldet und brauchst danach wieder dein gufo-Passwort.')
                                 : T('konto.frage.loesen', 'Verknüpfung lösen? Danach brauchst du wieder dein gufo-Passwort.'))) return;
          await senden('DELETE');
        };
      } else if (p.kopfzeilen && p.kopfzeilen_konto === 'frei' && !p.sitzung) {
        stand.textContent = T('konto.stand.frei.tun', 'Noch nicht verknüpft. Du bist beim Anmelde-Dienst angemeldet als {email}. Drücke „Jetzt verknüpfen“, dann meldet gufo dich künftig ohne Passwort an.', { email: p.kopfzeilen_email || '?' }) + adminText;
        tun.textContent = T('konto.verknuepfen', 'Jetzt verknüpfen');
        tun.onclick = () => senden('POST');
      } else if (p.kopfzeilen && p.kopfzeilen_konto === 'anderes') {
        titel('konto.titel.anderes', 'Anmelde-Konto gehört zu einem anderen gufo-Konto');
        dlg.classList.add('gufo-konto-fremd');
        stand.textContent = T('konto.stand.anderes', 'Dein Anmelde-Konto ({email}) ist schon mit einem anderen gufo-Konto verknüpft. Dort zuerst lösen.', { email: p.kopfzeilen_email || '?' });
        tun.hidden = true;
      } else {
        stand.textContent = T('konto.stand.ohne', 'Nicht verknüpft. Zum Verknüpfen diese Seite über die Adresse des Anmelde-Dienstes öffnen und mit dem gufo-Passwort anmelden.');
        tun.hidden = true;
      }
    };
    const lesen = async () => {
      const r = await fetch0('/router/me', { cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      nutzer = await r.json(); window.gufoNutzer = nutzer;
      zeigen(nutzer.proxy_login || {});
    };
    const senden = async methode => {
      tun.disabled = true; melden(T('konto.laeuft', 'wird gespeichert …'));
      try {
        const r = await fetch0('/router/me/verknuepfung', { method: methode, cache: 'no-store' });
        const d = await r.json().catch(() => ({}));
        const code = d.error && d.error.code;
        if (r.ok && methode === 'POST') {
          melden(d.admin_ausgenommen ? T('konto.ok.verknuepft.admin', 'Verknüpft. Als Admin meldest du dich weiter mit dem gufo-Passwort an.')
                                     : T('konto.ok.verknuepft', 'Verknüpft. Ab jetzt meldet gufo dich über den Anmelde-Dienst von selbst an.'), 'ok');
          await lesen();
        }
        else if (r.ok) {
          melden(T('konto.ok.geloest', 'Verknüpfung gelöst.'), 'ok');
          if (d.abgemeldet) { location.href = (typeof d.weiter === 'string' && /^https?:\/\//i.test(d.weiter)) ? d.weiter : '/login/'; return; }
          await lesen();
        }
        else if (code === 'link_taken') melden(T('konto.fehler.vergeben', 'Dieses Anmelde-Konto ist schon mit einem anderen gufo-Konto verknüpft.'), 'err');
        else if (code === 'already_linked') melden(T('konto.fehler.schon', 'Dein gufo-Konto ist schon mit einem anderen Anmelde-Konto verknüpft. Erst lösen.'), 'err');
        else if (code === 'link_needs_login') melden(T('konto.fehler.passwort', 'Verknüpfen geht nur nach Anmeldung mit dem gufo-Passwort.'), 'err');
        else if (code === 'proxy_headers_missing') melden(T('konto.fehler.ohne', 'Diese Seite kommt gerade nicht über den Anmelde-Dienst. Bitte über dessen Adresse öffnen.'), 'err');
        else if (code === 'not_linked') { melden(T('konto.fehler.nicht', 'Das Konto ist nicht verknüpft.'), 'err'); await lesen(); }
        else melden(T('konto.fehler', 'Fehler {status}: {text}', { status: r.status, text: (d.error && d.error.message) || '' }), 'err');
      } catch (e) { melden(T('konto.netz', 'Router nicht erreichbar.'), 'err'); }
      finally { tun.disabled = false; }
    };
    melden('');
    zeigen(nutzer.proxy_login || {});
    dlg.showModal();
    try { await lesen(); } catch (e) { melden(T('konto.netz', 'Router nicht erreichbar.'), 'err'); }
  }

  // 2.2.35 Konto löschen: eigener Dialog im Seiten-HTML. Der Stand (Passwort nötig? letzter Admin?) kommt aus /router/me.
  function loeschenDialog() {
    const kl = (nutzer && nutzer.konto_loeschen) || {};
    let dlg = document.querySelector('.gufo-loeschen');
    if (!dlg) {
      dlg = document.createElement('dialog'); dlg.className = 'gufo-loeschen';
      dlg.innerHTML = '<form method="dialog" class="gufo-loeschen-form">'
        + '<h3 data-t="gemeinsam.anmeldung.loeschen.titel">Konto löschen</h3>'
        + '<p class="gufo-loeschen-text gufo-loeschen-was"></p>'
        + '<p class="gufo-loeschen-text gufo-loeschen-partner" hidden data-t="gemeinsam.anmeldung.loeschen.partner">Gibt es einen zweiten gufo-Rechner, wird dein Konto dort mit gelöscht.</p>'
        + '<p class="gufo-loeschen-text gufo-loeschen-letzter" hidden data-t="gemeinsam.anmeldung.loeschen.letzter">Du bist der letzte Admin. Dieses Konto kann sich nicht selbst löschen; lege zuerst einen zweiten Admin an.</p>'
        + '<label class="gufo-loeschen-feld-name"><span class="gufo-loeschen-namehinweis"></span><input type="text" name="bestaetigung" autocomplete="off" autocapitalize="none" spellcheck="false" required></label>'
        + '<label class="gufo-loeschen-feld-pw"><span data-t="gemeinsam.anmeldung.loeschen.passwort">Dein Passwort</span><input type="password" name="passwort" autocomplete="current-password"></label>'
        + '<p class="gufo-loeschen-meldung" aria-live="polite"></p>'
        + '<div class="gufo-loeschen-knoepfe"><button type="submit" class="gefahr" data-t="gemeinsam.anmeldung.loeschen.los">Endgültig löschen</button>'
        + '<button type="button" class="weiter" hidden data-t="gemeinsam.anmeldung.loeschen.weiter">Weiter</button>'
        + '<button type="button" class="zu" data-t="gemeinsam.anmeldung.loeschen.abbrechen">Abbrechen</button></div></form>';
      document.body.append(dlg);
      const css = document.createElement('style');
      css.textContent = `.gufo-loeschen{border:1px solid var(--line,#dcdcd7);border-radius:12px;background:var(--card,#fff);color:var(--text,#1d1d1f);padding:16px;max-width:min(460px,92vw)}
.gufo-loeschen::backdrop{background:rgba(0,0,0,.4)}
.gufo-loeschen h3{margin:0 0 8px;font-size:16px}
.gufo-loeschen [hidden]{display:none}
.gufo-loeschen-text{font-size:14px;margin:8px 0}
.gufo-loeschen-was{border-left:4px solid var(--err,#b3261e);padding-left:10px}
.gufo-loeschen-letzter{border-left:4px solid var(--warn,#a15c00);padding-left:10px;font-weight:600}
.gufo-loeschen label{display:block;font-size:13px;color:var(--muted,#6b6b70);margin:10px 0 2px}
.gufo-loeschen input{display:block;width:100%;box-sizing:border-box;font:inherit;font-size:16px;padding:8px 10px;margin-top:2px;border:1px solid var(--line,#dcdcd7);border-radius:8px;background:var(--bg,#f6f6f4);color:var(--text,#1d1d1f);min-height:44px}
.gufo-loeschen-meldung{font-size:14px;min-height:20px;margin:10px 0 0}
.gufo-loeschen-meldung.err{color:var(--err,#b3261e);font-weight:600}.gufo-loeschen-meldung.ok{color:var(--ok,#1e7a3c);font-weight:600}
.gufo-loeschen-knoepfe{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap}
.gufo-loeschen-knoepfe button{font:inherit;font-size:14px;min-height:40px;padding:4px 14px;border-radius:8px;cursor:pointer;background:transparent;color:var(--text,#1d1d1f);border:1px solid var(--line,#dcdcd7)}
.gufo-loeschen-knoepfe button.gefahr{background:var(--err,#b3261e);color:#fff;border-color:var(--err,#b3261e);font-weight:600}
.gufo-loeschen-knoepfe button.weiter{background:var(--accent,#5b4fc4);color:var(--on-accent,#fff);border-color:var(--accent,#5b4fc4);font-weight:600}
.gufo-loeschen-knoepfe button:disabled{opacity:.6;cursor:default}
@media (max-width:640px),(pointer:coarse){.gufo-loeschen-knoepfe button{min-height:44px}}`;
      document.head.append(css);
      dlg.querySelector('button.zu').onclick = () => dlg.close();
      if (window.gufoSprache) gufoSprache.apply(dlg);
    }
    const form = dlg.querySelector('form');
    const name = (nutzer && nutzer.name) || '';
    const meldung = dlg.querySelector('.gufo-loeschen-meldung');
    const melden = (text, art) => { meldung.textContent = text; meldung.className = 'gufo-loeschen-meldung' + (art ? ' ' + art : ''); };
    const los = form.querySelector('button.gefahr'), weiterKnopf = form.querySelector('button.weiter'), zu = form.querySelector('button.zu');
    const feldName = form.querySelector('.gufo-loeschen-feld-name'), feldPw = form.querySelector('.gufo-loeschen-feld-pw');
    // Texte mit dem Namen per textContent (nie als HTML).
    dlg.querySelector('.gufo-loeschen-was').textContent = T('loeschen.text', 'Das löscht dein gufo-Konto „{name}“ endgültig: deine gespeicherten Chats, deine Ergebnisse (Bilder, Videos, Audio, 3D, Aufträge in der Ablage), deine Anmeldungen und die Verknüpfung mit dem Anmelde-Dienst. Das lässt sich nicht rückgängig machen.', { name });
    dlg.querySelector('.gufo-loeschen-namehinweis').textContent = T('loeschen.name', 'Zur Bestätigung deinen Nutzernamen eintippen: {name}', { name });
    dlg.querySelector('.gufo-loeschen-partner').hidden = !kl.partner;
    const letzter = !!kl.letzter_admin;
    dlg.querySelector('.gufo-loeschen-letzter').hidden = !letzter;
    feldName.hidden = letzter;
    feldPw.hidden = letzter || !kl.passwort;
    form.elements.passwort.required = !letzter && !!kl.passwort;
    form.elements.bestaetigung.required = !letzter;
    los.hidden = letzter; los.disabled = false;
    weiterKnopf.hidden = true; zu.hidden = false;
    form.reset(); melden('');
    let ziel = '';
    const gehen = () => { location.href = ziel || '/login/?geloescht=1'; };
    weiterKnopf.onclick = gehen;
    form.onsubmit = async ev => {
      ev.preventDefault();
      if (letzter) return;
      const bestaetigung = form.elements.bestaetigung.value.trim();
      if (bestaetigung.toLowerCase() !== name.toLowerCase()) { melden(T('loeschen.fehler.name', 'Der Name stimmt nicht. Bitte genau „{name}“ eintippen.', { name }), 'err'); return; }
      los.disabled = true; melden(T('loeschen.laeuft', 'wird gelöscht …'));
      try {
        const body = { bestaetigung };
        if (kl.passwort) body.passwort = form.elements.passwort.value;
        const r = await fetch('/router/me/loeschen', { method: 'POST', cache: 'no-store', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
        const d = await r.json().catch(() => ({}));
        const code = d.error && d.error.code;
        if (r.ok) {
          // Nur eine http(s)-Adresse aus dem Preset des Routers (Abmelde-Adresse des Anmelde-Dienstes).
          if (typeof d.weiter === 'string' && /^https?:\/\//i.test(d.weiter)) ziel = d.weiter;
          kontoWeg = true;
          let text = T('loeschen.ok', 'Dein Konto ist gelöscht.');
          if (d.partner === 'erledigt') text += ' ' + T('loeschen.ok.partner', 'Auch auf dem zweiten Rechner ist alles gelöscht.');
          else if (d.partner === 'offen') text += ' ' + T('loeschen.ok.offen', 'Der zweite Rechner ist gerade nicht erreichbar. Dort wird gelöscht, sobald er wieder erreichbar ist.');
          melden(text, 'ok');
          feldName.hidden = true; feldPw.hidden = true; los.hidden = true; zu.hidden = true; weiterKnopf.hidden = false;
          // Der Dialog bleibt offen, bis „Weiter“ gedrückt ist (Esc führt auch weiter: das Konto gibt es nicht mehr).
          dlg.addEventListener('close', gehen, { once: true });
          weiterKnopf.focus();
          return;
        }
        if (code === 'confirmation_mismatch') melden(T('loeschen.fehler.name', 'Der Name stimmt nicht. Bitte genau „{name}“ eintippen.', { name }), 'err');
        else if (code === 'wrong_password') melden(T('loeschen.fehler.passwort', 'Das Passwort ist falsch.'), 'err');
        else if (code === 'last_admin') melden(T('loeschen.fehler.letzter', 'Du bist der letzte Admin. Lege zuerst einen zweiten Admin an.'), 'err');
        else if (code === 'account_delete_not_allowed') melden(T('loeschen.fehler.dienst', 'Dienstkonten löscht der Admin.'), 'err');
        else if (r.status === 429) melden(T('loeschen.fehler.gesperrt', 'Zu viele Fehlversuche, bitte {s} Sekunden warten.', { s: r.headers.get('Retry-After') || 60 }), 'err');
        else melden(T('loeschen.fehler', 'Fehler {status}: {text}', { status: r.status, text: (d.error && d.error.message) || '' }), 'err');
      } catch (e) { melden(T('loeschen.netz', 'Router nicht erreichbar.'), 'err'); }
      los.disabled = false;
    };
    dlg.showModal();
    if (!letzter) form.elements.bestaetigung.focus();
  }

  // Passwort ändern: Dialog mit drei Feldern; Fehler in Klartext, nach Erfolg „gespeichert“.
  function passwortDialog() {
    let dlg = document.querySelector('.gufo-passwort');
    if (!dlg) {
      dlg = document.createElement('dialog'); dlg.className = 'gufo-passwort';
      dlg.innerHTML = '<form method="dialog" class="gufo-passwort-form">'
        + '<h3 data-t="gemeinsam.anmeldung.passwort.titel">Passwort ändern</h3>'
        + '<label><span data-t="gemeinsam.anmeldung.passwort.alt">Altes Passwort</span><input type="password" name="alt" autocomplete="current-password" required></label>'
        + '<label><span data-t="gemeinsam.anmeldung.passwort.neu">Neues Passwort (mind. 4 Zeichen)</span><input type="password" name="neu" autocomplete="new-password" required minlength="4"></label>'
        + '<label><span data-t="gemeinsam.anmeldung.passwort.wieder">Neues Passwort wiederholen</span><input type="password" name="wieder" autocomplete="new-password" required></label>'
        + '<p class="gufo-passwort-meldung" aria-live="polite"></p>'
        + '<div class="gufo-passwort-knoepfe"><button type="submit" class="haupt" data-t="gemeinsam.anmeldung.passwort.speichern">Speichern</button>'
        + '<button type="button" class="zu" data-t="gemeinsam.anmeldung.passwort.abbrechen">Abbrechen</button></div></form>';
      document.body.append(dlg);
      const css = document.createElement('style');
      css.textContent = `.gufo-passwort{border:1px solid var(--line,#dcdcd7);border-radius:12px;background:var(--card,#fff);color:var(--text,#1d1d1f);padding:16px;max-width:min(420px,92vw)}
.gufo-passwort::backdrop{background:rgba(0,0,0,.4)}
.gufo-passwort h3{margin:0 0 8px;font-size:16px}
.gufo-passwort label{display:block;font-size:13px;color:var(--muted,#6b6b70);margin:8px 0 2px}
.gufo-passwort input{display:block;width:100%;box-sizing:border-box;font:inherit;font-size:16px;padding:8px 10px;margin-top:2px;border:1px solid var(--line,#dcdcd7);border-radius:8px;background:var(--bg,#f6f6f4);color:var(--text,#1d1d1f);min-height:44px}
.gufo-passwort-meldung{font-size:14px;min-height:20px;margin:10px 0 0}
.gufo-passwort-meldung.err{color:var(--err,#b3261e);font-weight:600}.gufo-passwort-meldung.ok{color:var(--ok,#1e7a3c);font-weight:600}
.gufo-passwort-knoepfe{display:flex;gap:8px;margin-top:10px}
.gufo-passwort-knoepfe button{font:inherit;font-size:14px;min-height:40px;padding:4px 14px;border-radius:8px;cursor:pointer;background:transparent;color:var(--text,#1d1d1f);border:1px solid var(--line,#dcdcd7)}
.gufo-passwort-knoepfe button.haupt{background:var(--accent,#5b4fc4);color:var(--on-accent,#fff);border-color:var(--accent,#5b4fc4);font-weight:600}
.gufo-passwort-knoepfe button:disabled{opacity:.6;cursor:default}`;
      document.head.append(css);
      const form = dlg.querySelector('form');
      const meldung = dlg.querySelector('.gufo-passwort-meldung');
      const melden = (text, art) => { meldung.textContent = text; meldung.className = 'gufo-passwort-meldung' + (art ? ' ' + art : ''); };
      dlg.querySelector('button.zu').onclick = () => dlg.close();
      form.addEventListener('submit', async ev => {
        ev.preventDefault();
        const alt = form.elements.alt.value, neu = form.elements.neu.value, wieder = form.elements.wieder.value;
        if (neu.length < 4) { melden(T('passwort.kurz', 'Das neue Passwort braucht mindestens 4 Zeichen.'), 'err'); return; }
        if (neu !== wieder) { melden(T('passwort.ungleich', 'Die Wiederholung stimmt nicht mit dem neuen Passwort überein.'), 'err'); return; }
        const knopf = form.querySelector('button.haupt'); knopf.disabled = true;
        melden(T('passwort.laeuft', 'wird gespeichert …'));
        try {
          const r = await fetch('/router/me/passwort', { method: 'POST', cache: 'no-store', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ alt, neu }) });
          const d = await r.json().catch(() => ({}));
          const code = d.error && d.error.code;
          if (r.ok) { melden(T('passwort.ok', 'Gespeichert. Andere Geräte müssen sich neu anmelden.'), 'ok'); form.reset(); setTimeout(() => dlg.close(), 1500); }
          else if (code === 'wrong_password') melden(T('passwort.falsch', 'Das alte Passwort ist falsch.'), 'err');
          else if (code === 'invalid_password') melden(T('passwort.kurz', 'Das neue Passwort braucht mindestens 4 Zeichen.'), 'err');
          else if (r.status === 429) melden(T('passwort.gesperrt', 'Zu viele Fehlversuche, bitte {s} Sekunden warten.', { s: r.headers.get('Retry-After') || 60 }), 'err');
          else melden(T('passwort.fehler', 'Fehler {status}: {text}', { status: r.status, text: (d.error && d.error.message) || '' }), 'err');
        } catch (e) { melden(T('passwort.netz', 'Router nicht erreichbar.'), 'err'); }
        finally { knopf.disabled = false; }
      });
      if (window.gufoSprache) gufoSprache.apply(dlg);
    }
    dlg.querySelector('.gufo-passwort-meldung').textContent = '';
    dlg.querySelector('form').reset();
    dlg.showModal();
    dlg.querySelector('input[name=alt]').focus();
  }

  // Sitzung läuft während der Arbeit ab: 401 vom eigenen Router -> Anmeldeseite (nicht für den Partner-Router).
  // 2.2.35: Umleitung des vorgeschalteten Anmelde-Dienstes (302, seine Sitzung ist abgelaufen) -> Seite neu laden.
  const fetch0 = window.fetch;
  const eigeneAdresse = eingabe => {
    try { return new URL(typeof eingabe === 'string' ? eingabe : (eingabe && eingabe.url) || String(eingabe), location.href).origin === location.origin; }
    catch (e) { return false; }
  };
  // true = die Seite lädt neu; false = gerade erst neu geladen (keine Schleife), der Aufrufer bekommt die Antwort.
  const neuLaden = () => {
    try {
      const vorher = Number(sessionStorage.getItem('gufo.neuLaden') || 0);
      if (Date.now() - vorher < 10000) return false;
      sessionStorage.setItem('gufo.neuLaden', String(Date.now()));
    } catch (e) {}
    location.reload();
    return true;
  };
  window.fetch = async function (eingabe, init) {
    const eigen = eigeneAdresse(eingabe);
    const manuell = eigen && !(init && init.redirect);
    const r = await fetch0.call(this, eingabe, manuell ? Object.assign({}, init || {}, { redirect: 'manual' }) : init);
    if (manuell && r.type === 'opaqueredirect' && neuLaden()) return new Promise(() => {});   // wartet, bis die Seite neu lädt
    try {
      if (r.status === 401 && nutzer && nutzer.auth !== 'off' && !kontoWeg) {
        const u = new URL(typeof eingabe === 'string' ? eingabe : eingabe.url, location.href);
        if (u.origin === location.origin && !/^\/(login|logout|router\/me)$/.test(u.pathname)) zurLogin();
      }
    } catch (e) {}
    return r;
  };

  async function start() {
    let r;
    try { r = await fetch0('/router/me', { cache: 'no-store', redirect: 'manual' }); } catch (e) { return; }   // Router weg: Seite zeigt es selbst
    if (r.type === 'opaqueredirect') { neuLaden(); return; }                        // 2.2.35: Anmelde-Dienst leitet um
    if (r.status === 401) { zurLogin(); return; }
    if (!r.ok) return;                                                               // älterer Router ohne /router/me
    try { nutzer = await r.json(); } catch (e) { return; }
    window.gufoNutzer = nutzer;
    const zeichnen = () => { leiste(); ausblenden(); };
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', zeichnen); else zeichnen();
    window.dispatchEvent(new CustomEvent('gufo-nutzer', { detail: nutzer }));
  }
  window.gufoDarf = darf;
  start();
})();
