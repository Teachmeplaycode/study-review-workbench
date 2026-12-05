import type { GradedQuestion, LanguageReview, MathQuestionType, QuestionVisual } from '../../types'
import { isChoiceQuestion, isVisualOnlyQuestion } from '../questions/visualQuestion'
import { hasMathAnswer, isMathImage, isMathQuestionType, mathResponse } from '../questions/mathResponse'
import { judgeRequest } from './codeReview'

type ReviewType = 'translation' | 'writing' | 'reading' | 'short' | MathQuestionType

function reviewType(result: GradedQuestion): ReviewType | undefined {
  const { question, userAnswer } = result
  const { type } = question
  if (isMathQuestionType(type)) return hasMathAnswer(type, userAnswer) ? type : undefined
  if (isVisualOnlyQuestion(question) || isChoiceQuestion(question) || typeof userAnswer !== 'string' || !userAnswer.trim()) return
  if (type === 'translation' || type === 'writing' || type === 'reading' || type === 'short') return type
}

export function needsLanguageReview(result: GradedQuestion): boolean {
  return !result.languageReview && Boolean(reviewType(result))
}

async function questionImage(visual: QuestionVisual, assetUrl?: string): Promise<string> {
  if (!assetUrl) throw new Error('题面截图暂未加载，无法判题')
  const image = new Image()
  image.src = assetUrl
  await image.decode()
  const { x, y, width, height } = visual.box
  const left = Math.max(0, Math.floor(x * image.naturalWidth))
  const top = Math.max(0, Math.floor(y * image.naturalHeight))
  const cropWidth = Math.min(Math.ceil(width * image.naturalWidth), image.naturalWidth - left)
  const cropHeight = Math.min(Math.ceil(height * image.naturalHeight), image.naturalHeight - top)
  if (!Number.isFinite(cropWidth) || !Number.isFinite(cropHeight) || cropWidth <= 0 || cropHeight <= 0) {
    throw new Error('题面截图范围无效')
  }
  const scale = Math.min(1, 1600 / Math.max(cropWidth, cropHeight))
  const canvas = document.createElement('canvas')
  canvas.width = Math.max(1, Math.round(cropWidth * scale))
  canvas.height = Math.max(1, Math.round(cropHeight * scale))
  const context = canvas.getContext('2d', { alpha: false })
  if (!context) throw new Error('当前浏览器无法准备题面截图')
  context.fillStyle = '#fff'
  context.fillRect(0, 0, canvas.width, canvas.height)
  context.drawImage(image, left, top, cropWidth, cropHeight, 0, 0, canvas.width, canvas.height)
  return canvas.toDataURL('image/jpeg', 0.9)
}

export async function requestLanguageReview(result: GradedQuestion, assetUrl?: string): Promise<LanguageReview> {
  const { question, userAnswer } = result
  const type = reviewType(result)
  if (!type) throw new Error('本题没有可判的作答')
  let answer = userAnswer
  let image: string | undefined
  let problemImage: string | undefined
  let rubric: string | undefined
  if (isMathQuestionType(type)) {
    const [finalResult, working, attachment] = mathResponse(userAnswer)
    answer = [finalResult.trim() && `结果：${finalResult.trim()}`, working.trim()].filter(Boolean).join('\n')
    image = isMathImage(attachment) ? attachment : undefined
    if (question.visual && question.visual.source !== 'synthetic_text') {
      problemImage = await questionImage(question.visual, assetUrl)
    }
    rubric = question.explanation?.slice(0, 8000)
  }
  return judgeRequest('/api/language/review', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      type,
      stem: question.stem,
      passage: question.passage,
      answer,
      image,
      problemImage,
      rubric,
      reference: question.answer.trim().slice(0, 8000),
    }),
  })
}
