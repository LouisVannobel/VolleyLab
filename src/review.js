import { fmt } from './stats.js'

export function shirtFor(review, id, start) {
  return review?.shirts.find((s) => s.id === id && s.start === start)
}

export function trackLabel(review, player, frame) {
  if (!review?.shirts.length) return player.id
  const segment = player.segments.find(([start, end]) => start <= frame && frame < end)
  const shirt = shirtFor(review, player.id, segment?.[0])
  return shirt ? player.id + ' · ' + shirt.number : player.id
}

export function contactLabel(contact) {
  return contact.kind + (contact.uncertain ? ' ?' : '')
}

export function editReview({ $, dialog, api, data, key, frame, selected, part, jump, refresh }, field) {
  const { review, fps } = data
  const contact = field === 'contacts'
  const original = contact
    ? review.contacts.find((c) => c.frame === frame)
    : shirtFor(review, selected, part.start)
  const seconds = (k) => fmt(k / fps, 2) + ' s'
  const title = contact ? 'Contact à ' + seconds(frame) : 'Maillot de la piste ' + selected
  const fields = contact
    ? `<label>Geste ou contact
        <select id="kind">
          <option>Service</option><option>Réception</option><option>Passe</option>
          <option>Attaque</option><option>Bloc</option><option>Défense</option>
          <option>Filet</option><option>Sol</option><option>Autre</option>
        </select>
      </label>
      <label><input id="uncertain" type="checkbox">Incertain</label>`
    : '<label>Numéro <input id="number" type="number" required min="0" max="99"></label>'
  const note = contact
    ? 'Repère manuel sur l’image en pause. Un seul repère par image.'
    : `Portion ${part.index + 1} · ${seconds(part.start)} à ${seconds(part.end - 1)}. Vérifie le maillot sur toute la portion, surtout après un croisement.`
  dialog(
    title,
    `<p>${note}</p>
    <form id="reviewForm">
      <div class="row">${fields}</div>
      <div class="row"><button class="accent">Enregistrer</button>
      ${original ? '<button value="remove" formnovalidate>Retirer</button>' : ''}</div>
      <p class="message" role="alert"></p>
    </form>`,
  )
  if (contact) {
    $('kind').value = original?.kind ?? 'Autre'
    $('uncertain').checked = original?.uncertain ?? false
    if (review.contacts.length) {
      $('modal').insertAdjacentHTML(
        'beforeend',
        '<h3>Revoir les contacts annotés</h3><div class="row" id="markers"></div>',
      )
      for (const c of review.contacts) {
        const b = document.createElement('button')
        b.textContent = seconds(c.frame) + ' · ' + contactLabel(c)
        b.onclick = () => {
          $('dialog').close()
          jump(c.frame)
        }
        $('markers').append(b)
      }
    }
  } else {
    $('number').value = original?.number ?? ''
    $('number').focus()
  }
  const form = $('reviewForm')
  form.onsubmit = async (e) => {
    e.preventDefault()
    const items = review[field].filter((item) => item !== original)
    if (e.submitter?.value !== 'remove') {
      items.push(
        contact
          ? { frame, kind: $('kind').value, uncertain: $('uncertain').checked }
          : { id: selected, start: part.start, number: $('number').valueAsNumber },
      )
    }
    for (const b of form.querySelectorAll('button')) b.disabled = true
    try {
      data.review = await api('review/' + key, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...review, [field]: items }),
      })
      if (form.isConnected) $('dialog').close()
      refresh()
    } catch (error) {
      form.querySelector('[role=alert]').textContent = error.message
      for (const b of form.querySelectorAll('button')) b.disabled = false
    }
  }
}
