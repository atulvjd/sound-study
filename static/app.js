const $ = selector => document.querySelector(selector)
const file = $('input'), box = $('textarea'), statusLine = $('#status')
let topicId, busy = false

function lock(value) {
  busy = file.disabled = value
  box.disabled = $('form button').disabled = value || !topicId
  $('#examples').hidden = value || !topicId
}

async function post(path, body) {
  const options = {method:'POST', body}
  if (path === '/chat') {
    options.headers = {'Content-Type':'application/json'}
    options.body = JSON.stringify(body)
  }
  const response = await fetch(path, options)
  const data = await response.json()
  if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Please check your input.')
  return data
}

const drop = $('#drop')
file.onchange = () => {
  upload(file.files[0])
  file.value = ''
}
drop.ondragover = event => {
  event.preventDefault()
  if (!busy) drop.classList.add('dragging')
}
drop.ondragleave = () => drop.classList.remove('dragging')
drop.ondrop = event => {
  event.preventDefault()
  drop.classList.remove('dragging')
  upload(event.dataTransfer.files[0])
}

async function upload(pdf) {
  if (!pdf || busy) return
  statusLine.classList.remove('error')
  if (pdf.size > 15 * 1024 ** 2 || !/\.pdf$/i.test(pdf.name)) {
    statusLine.classList.add('error')
    statusLine.textContent = 'Choose a PDF up to 15 MB.'
    return
  }
  lock(true)
  statusLine.textContent = 'Reading ' + pdf.name + '…'
  const body = new FormData()
  body.append('file', pdf)
  try {
    const data = await post('/upload', body)
    topicId = data.topicId
    document.body.classList.add('ready')
    $('#fileName').textContent = pdf.name
    statusLine.textContent = data.figures ? data.figures + (data.figures === 1 ? ' figure' : ' figures') + ' indexed' : 'Ready for questions · No figures detected'
    $('#chat').replaceChildren()
    $('#intro').hidden = false
    box.value = ''
    $('label b').textContent = 'Change PDF'
  } catch (error) {
    statusLine.classList.add('error')
    statusLine.textContent = error.message
  } finally {
    lock(false)
    if (topicId) box.focus()
  }
}

function add(parent, tag, text) {
  const el = document.createElement(tag)
  el.textContent = text
  parent.append(el)
  return el
}

$('form').onsubmit = async event => {
  event.preventDefault()
  const question = box.value.trim()
  if (!question || busy || !topicId) return
  lock(true)
  $('#intro').hidden = true
  box.value = ''
  const turn = add($('#chat'), 'article', '')
  add(turn, 'h2', question)
  const reply = add(turn, 'p', 'Checking the document…')
  turn.scrollIntoView()
  try {
    const {answer, image, sources} = await post('/chat', {topicId, question})
    reply.textContent = answer
    if (image) {
      const figure = add(turn,'figure','')
      const link = add(figure, 'a', '')
      link.target = '_blank'
      link.rel = 'noopener'
      const img = add(link,'img','')
      link.href = img.src = '/figures/' + image.filename
      img.alt = image.description
      add(figure,'figcaption',image.captioned ? image.title + ' · Page ' + image.page : image.title)
    }
    if (sources.length) {
      const details = add(turn,'details','')
      const pages = [...new Set(sources.map(s => s.page))]
      add(details, 'summary', 'View passages from ' + (pages.length === 1 ? 'page ' : 'pages ') + pages.join(', '))
      for (const source of sources) {
        add(details, 'p', 'Page ' + source.page + '\n' + source.text)
      }
    }
  } catch (error) {
    reply.textContent = error.message
    box.value = question
  } finally {
    lock(false)
    box.focus({preventScroll:true})
    turn.scrollIntoView({block:'start'})
  }
}
box.onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault()
    $('form').requestSubmit()
  }
}
document.querySelectorAll('#examples button').forEach(button => {
  button.onclick = () => { box.value = button.textContent; $('form').requestSubmit() }
})
