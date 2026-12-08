import { expect, test } from '@playwright/test'

/**
 * Core journey: register -> search -> open a film -> rate it -> add to watchlist ->
 * request recommendations -> receive recommendations whose explanations cite the rated film.
 * Every step asserts on data coming back from the real API, not just on page loads.
 */
test('core user journey', async ({ page, isMobile }) => {
  const email = `e2e-${Date.now()}-${Math.floor(Math.random() * 1e6)}@example.com`

  await page.goto('/register')
  await page.getByLabel('Display name').fill('E2E Viewer')
  await page.getByLabel('Email').fill(email)
  await page.getByLabel('Password').fill('E2eViewer2026')
  await page.getByRole('button', { name: 'Create account' }).click()
  await expect(page).toHaveURL(/for-you/)
  await expect(page.getByRole('heading', { name: 'Teach CINEVERSE your taste' })).toBeVisible()

  // natural-language search
  await page.goto('/')
  await page.getByLabel('Describe the movie you want').fill('a mind-bending science fiction movie with a twist ending')
  await page.getByRole('button', { name: /^Search$/ }).click()
  await expect(page.getByText('Understood:')).toBeVisible()
  await expect(page.locator('section#search span', { hasText: 'Sci-Fi' }).first()).toBeVisible()
  const first = page.locator('section#search ol > li').first()
  await expect(first).toBeVisible()
  const title = (await first.locator('h3').innerText()).trim()
  expect(title.length).toBeGreaterThan(0)

  // detail page
  await first.locator('a').click()
  await expect(page.getByRole('heading', { level: 1, name: title })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Why You Might Like This Movie' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Movie DNA' })).toBeVisible()

  // rate 4.5 and verify the server stored it
  const rated = page.waitForResponse((r) => r.url().includes('/rating') && r.request().method() === 'PUT')
  await page.getByRole('radio', { name: '4.5 stars' }).click()
  const ratingRes = await rated
  expect(ratingRes.status()).toBe(200)
  expect((await ratingRes.json()).rating).toBe(4.5)
  await expect(page.getByText('Rated 4.5 stars')).toBeVisible()

  // add to watchlist
  await page.getByRole('button', { name: 'Add to watchlist' }).click()
  await expect(page.getByRole('button', { name: 'In watchlist' })).toBeVisible()
  await page.goto('/watchlist')
  await expect(page.getByRole('link', { name: new RegExp(`^${title.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`) }).first()).toBeVisible()

  // recommendations with explanations grounded in the rating we just made
  await page.goto('/for-you')
  const recs = page.locator('main ol > li')
  await expect(recs.first()).toBeVisible()
  expect(await recs.count()).toBeGreaterThanOrEqual(10)
  await expect(page.getByText(`Because you rated ${title} 4.5★`).first()).toBeVisible()
  // the watchlisted, rated film itself is not recommended back
  await expect(page.locator('main ol > li a', { hasText: new RegExp(`^${title.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}$`) })).toHaveCount(0)

  if (!isMobile) {
    await page.goto('/insights')
    await expect(page.getByText(/Rate at least/).first()).toBeVisible()
  }
})
