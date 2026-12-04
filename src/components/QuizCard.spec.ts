import { flushPromises, mount } from '@vue/test-utils'
import { createPinia } from 'pinia'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { useReviewStore } from '../stores/review'
import type { QuizQuestion } from '../types'
import QuizCard from './QuizCard.vue'

const passage = 'The train had already left by the time she arrived.'

function openQuestion(type: 'translation' | 'writing' | 'reading', options: QuizQuestion['options'] = []): QuizQuestion {
  return { id: 'q1', type, sourceType: type, stem: 'Practice prompt', passage, options, answer: 'Reference answer',
    raw: '', confidence: 1, warnings: [], enabled: true }
}

function mountQuiz(question: QuizQuestion, value = '', enabled = true) {
  const pinia = createPinia()
  const store = useReviewStore(pinia)
  store.assist = { enabled, autoComplete: false }
  const wrapper = mount(QuizCard, {
    props: { question, index: 0, total: 1, value },
    global: { plugins: [pinia] },
  })
  return { wrapper, store }
}

afterEach(() => vi.unstubAllGlobals())

describe('open-language answer assistance', () => {
  it('honors the switch and skips reading questions with answer choices', async () => {
    const { wrapper, store } = mountQuiz(openQuestion('translation'), '', false)
    expect(wrapper.find('.answer-assist').exists()).toBe(false)
    store.assist.enabled = true
    await flushPromises()
    expect(wrapper.get('.answer-assist').text()).toContain('给个提示')
    expect(wrapper.get('.answer-assist').text()).not.toContain('续写一句')
    await wrapper.setProps({ question: openQuestion('reading', [{ label: 'A', text: 'First' }, { label: 'B', text: 'Second' }]) })
    expect(wrapper.find('.answer-assist').exists()).toBe(false)
    wrapper.unmount()
  })

  it('sends an open reading passage for a hint and counts a displayed hint once', async () => {
    const request = vi.fn(async (_url: string, _init: RequestInit) => Response.json({ text: '先回看转折处。' }))
    vi.stubGlobal('fetch', request)
    const { wrapper, store } = mountQuiz(openQuestion('reading'))
    await wrapper.get('.answer-assist footer button').trigger('click')
    await flushPromises()
    const [url, init] = request.mock.calls[0]
    expect(url).toBe('/api/assist/hint')
    expect(JSON.parse(String(init.body))).toMatchObject({ mode: 'hint', type: 'reading', passage, level: 1 })
    expect(wrapper.get('.assist-hints').text()).toContain('先回看转折处。')
    expect(store.hintUsage.q1).toBe(1)
    wrapper.unmount()
  })

  it('accepts a writing continuation with Tab and preserves the word boundary', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => Response.json({ text: 'in this context' })))
    const { wrapper, store } = mountQuiz(openQuestion('writing'), 'We can cooperate')
    await wrapper.get('.answer-assist footer button:nth-child(2)').trigger('click')
    await flushPromises()
    expect(wrapper.get('.assist-ghost').text()).toContain('in this context')
    await wrapper.get('textarea').trigger('keydown', { key: 'Tab', shiftKey: true })
    expect(wrapper.emitted('answer')).toBeUndefined()
    await wrapper.get('textarea').trigger('keydown', { key: 'Tab' })
    expect(wrapper.emitted('answer')).toEqual([['q1', 'We can cooperate in this context']])
    expect(store.hintUsage.q1).toBe(1)
    wrapper.unmount()
  })
})
