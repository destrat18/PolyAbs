void main(void)
{
    float x;
    float y;
    float u;
    float dx;
    float a;
    float x1;
    float y1;
    float u1;
    float w;

    /* GLOBAL ASSERTS */
    __ASTREE_global_assert((x;[-10.0,10.0]));
    __ASTREE_global_assert((y;[-10.0,10.0]));
    __ASTREE_global_assert((u;[-10.0,10.0]));
    __ASTREE_global_assert((dx;[0.0,10.0]));
    __ASTREE_global_assert((a;[-10.0,10.0]));
    __ASTREE_global_assert((x1;[-10.0,10.0]));
    __ASTREE_global_assert((y1;[-10.0,10.0]));
    __ASTREE_global_assert((u1;[-10.0,10.0]));
    __ASTREE_global_assert((w;[-10.0,10.0]));

    __ASTREE_known_range((x;[0.0,1.0]));
    __ASTREE_known_range((y;[1.0,1.0]));
    __ASTREE_known_range((u;[1.0,1.0]));
    __ASTREE_known_range((dx;[0.2,0.2]));
    __ASTREE_known_range((a;[2.0,2.0]));
    __ASTREE_known_range((x1;[-10.0,10.0]));
    __ASTREE_known_range((y1;[-10.0,10.0]));
    __ASTREE_known_range((u1;[-10.0,10.0]));
    __ASTREE_known_range((w;[0.5,1.0]));

    while (x < a) {
        x1 = (x + dx);
        y1 = (y + (u * dx));
        u1 = w;
        u1 = (u1 * w);
        u1 = (u1 * -1.0f);
        u1 = (u1 * y);
        u1 = (u1 * dx);
        u1 = (u + u1);
        x = x1;
        y = y1;
        u = u1;
    }
    __ASTREE_log_vars((x, y, u, dx, a, x1, y1, u1, w));
    __ASTREE_assert((
        (x >= -10.0f && x <= 10.0f && y >= -2.0f && y <= 2.0f && u >= -10.0f && u <= 10.0f && dx >= 0.0f && dx <= 10.0f && a >= -10.0f && a <= 10.0f && x1 >= -10.0f && x1 <= 10.0f && y1 >= -10.0f && y1 <= 10.0f && u1 >= -10.0f && u1 <= 10.0f && w >= -10.0f && w <= 10.0f)
    ));
}
