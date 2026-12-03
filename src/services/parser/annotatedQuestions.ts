import type { ParsedQuestion, QuestionType } from '../../types'

const answerMarker = /^\s*(?:参考答案|答案|回答|答)\s*[:：]\s*(.*)$/
const sectionMarker = /^\s*[一二三四五六七八九十]+[、.．]\s*(单项选择|多项选择|选择|填空|判断|简答|编程|计算|论述)题/
const numberedMarker = /^\s*(?:#{1,6}\s*)?\d+[.．、)]\s*(.+)$/
const typeMap: Record<string, QuestionType> = { 单项选择: 'choice', 多项选择: 'choice', 选择: 'choice', 填空: 'blank', 判断: 'true_false', 简答: 'short', 编程: 'code', 计算: 'short', 论述: 'short' }

type Block = { lines: string[]; hint?: QuestionType; number: number }

export function parseAnnotatedQuestions(text: string): ParsedQuestion[] {
  const blocks: Block[] = []
  let current: Block | undefined
  let hint: QuestionType | undefined
  let number = 0
  let answered = false

  for (const line of text.split('\n')) {
    const section = line.match(sectionMarker)
    if (section) {
      if (current) blocks.push(current)
      current = undefined
      hint = typeMap[section[1]]
      number = 0
      answered = false
      continue
    }
    if (!line.trim()) {
      if (current) current.lines.push(line)
      continue
    }
    const numbered = numberedMarker.test(line) || /^\s*编程题[一二三四五六七八九十\d]+/.test(line)
    const nextUnnumbered = answered && ['choice', 'blank', 'true_false'].includes(hint ?? '') && !answerMarker.test(line)
    if (numbered || nextUnnumbered || (!current && hint)) {
      if (current) blocks.push(current)
      current = { lines: [], hint, number: ++number }
      answered = false
    }
    if (!current) continue
    current.lines.push(line)
    if (answerMarker.test(line)) answered = true
  }
  if (current) blocks.push(current)
  return blocks.filter((block) => block.lines.some((line) => answerMarker.test(line))).map(parseBlock)
}

function parseBlock(block: Block, index: number): ParsedQuestion {
  const markerIndex = block.lines.findIndex((line) => answerMarker.test(line))
  const before = block.lines.slice(0, markerIndex).filter((line) => line.trim())
  const first = before.shift()?.replace(/^\s*(?:#{1,6}\s*)?\d+[.．、)]\s*/, '').trim() ?? ''
  const options = Array.from(before.join('\n').matchAll(/(?:^|\n|(?<=[^A-Za-z]))([A-H])\s*[.．、]\s*([\s\S]*?)(?=\s*[A-H]\s*[.．、]|$)/g))
    .map((match) => ({ label: match[1], text: match[2].trim() }))
  const rawAnswer = [block.lines[markerIndex].match(answerMarker)?.[1] ?? '', ...block.lines.slice(markerIndex + 1)].join('\n').trim()
  const type = block.hint ?? (options.length >= 2 ? 'choice' : /^[√×]/.test(rawAnswer) ? 'true_false' : /_{2,}/.test(first) ? 'blank' : 'short')
  let answer = rawAnswer
  let explanation = ''
  if (type === 'choice' || type === 'true_false') {
    const token = rawAnswer.match(type === 'choice' ? /^([A-H](?:[\s、,，]*[A-H])*)/ : /^([√×对错])/)
    if (token) {
      answer = token[1].replace(/[\s、,，]/g, '').replace('对', '√').replace('错', '×')
      explanation = rawAnswer.slice(token[0].length).trim().replace(/^[（(]([\s\S]*)[）)]$/, '$1')
    }
  } else if (type === 'blank') {
    const split = rawAnswer.search(/[\u3000\t]+[（(]| {2,}[（(]/)
    if (split >= 0) {
      answer = rawAnswer.slice(0, split).trim()
      explanation = rawAnswer.slice(split).trim().replace(/^[（(]([\s\S]*)[）)]$/, '$1')
    }
  }
  const stem = [first, ...(options.length ? before.filter((line) => !/^\s*[A-H]\s*[.．、]/.test(line)) : before)].join('\n').trim()
  const aliases = answer.match(/^(.+?)[（(]([^（）()]+)[）)]$/)
  const blankAnswers = type === 'blank'
    ? (stem.match(/_{2,}/g)?.length ?? 1) > 1
      ? answer.split(/[、,，;；\n]+/).map((value) => [value.trim()])
      : [aliases ? [aliases[1].trim(), aliases[2].trim(), answer] : [answer]]
    : undefined
  return {
    id: `q_${Date.now().toString(36)}_${index}`, type, stem, options, answer, explanation, blankAnswers,
    sourceLabel: `${{ choice: '选择题', true_false: '判断题', blank: '填空题', short: '简答题', code: '编程题', cloze: '挖空题' }[type]} ${block.number}`,
    answerSource: answer ? 'source' : 'missing', raw: block.lines.join('\n'), confidence: answer ? 0.95 : 0.5,
    warnings: answer ? [] : ['未识别到标准答案'], enabled: true,
  }
}
