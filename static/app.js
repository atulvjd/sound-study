const $ = selector => document.querySelector(selector)
const file = $('input'), box = $('textarea'), statusLine = $('#status')
let topicId, busy = false

function lock(value) {
  busy = file.disabled = value
  box.disabled = $('form button').disabled = value || !topicId
  $('#examples').hidden = value || !/sound/i.test($('#fileName').textContent) || !topicId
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

file.onchange = async () => {
  const pdf = file.files[0]
  if (!pdf) return
  file.value = ''
  lock(true)
  statusLine.textContent = 'Reading ' + pdf.name + '…'
  const body = new FormData()
  body.append('file', pdf)
  try {
    const data = await post('/upload', body)
    topicId = data.topicId
    $('#hint').textContent = 'Ask a question about this chapter. You can check the pages below each answer.'
    $('#fileName').textContent = pdf.name
    statusLine.textContent = data.chunks + ' passages ready'
    $('#chat').replaceChildren()
    $('#intro').hidden = false
    box.value = ''
    $('label b').textContent = 'Change PDF'
  } catch (error) {
    statusLine.textContent = error.message
  } finally { lock(false) }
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
  add(turn, 'h3', question)
  const reply = add(turn, 'p', 'Checking the chapter…')
  turn.scrollIntoView()
  try {
    const {answer, image, sources} = await post('/chat', {topicId, question})
    reply.textContent = answer
    if (image) {
      const figure = add(turn,'figure','')
      const img = add(figure,'img','')
      img.src = '/figures/' + image.filename
      img.alt = image.description
      add(figure,'figcaption',image.title)
    }
    if (sources.length) {
      const details = add(turn,'details','')
      add(details,'summary','Pages ' + [...new Set(sources.map(s => s.page))].join(', '))
      sources.forEach(s => add(details,'p','Page ' + s.page + ' — ' + s.text))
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
